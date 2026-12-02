package id.hoshisora.maps;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.minecraft.server.level.ServerPlayer;

import java.io.IOException;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Enforces the 5 live-player privacy rules inside the JVM before any snapshot leaves the server:
 * 1) unauthenticated EasyAuth, 2) vanished, 3) sneaking, 4) hidden zones, 5) /map hide opt-out.
 */
public final class PrivacyFilter {
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    private static final Class<?> PLAYER_AUTH_CLASS;
    private static final Method IS_AUTHENTICATED;
    private static final Method CAN_SKIP_AUTH;
    private static final Method VANISH_IS_VANISHED;

    static {
        Class<?> authCls = null;
        Method isAuth = null;
        Method canSkip = null;
        try {
            authCls = Class.forName("xyz.nikitacartes.easyauth.interfaces.PlayerAuth");
            isAuth = authCls.getMethod("easyAuth$isAuthenticated");
            canSkip = authCls.getMethod("easyAuth$canSkipAuth");
        } catch (ReflectiveOperationException ignored) {
        }
        PLAYER_AUTH_CLASS = authCls;
        IS_AUTHENTICATED = isAuth;
        CAN_SKIP_AUTH = canSkip;

        Method vanishMethod = null;
        try {
            Class<?> vanishApi = Class.forName("me.drex.vanish.api.VanishAPI");
            Class<?> entityCls = Class.forName("net.minecraft.world.entity.Entity");
            vanishMethod = vanishApi.getMethod("isVanished", entityCls);
        } catch (ReflectiveOperationException ignored) {
        }
        VANISH_IS_VANISHED = vanishMethod;
    }

    public record HiddenZone(String dimension, int minX, int maxX, int minZ, int maxZ) {
        public boolean contains(String dim, int x, int z) {
            return dimension.equals(dim)
                && x >= Math.min(minX, maxX) && x <= Math.max(minX, maxX)
                && z >= Math.min(minZ, maxZ) && z <= Math.max(minZ, maxZ);
        }
    }

    private final Set<UUID> optedOut = ConcurrentHashMap.newKeySet();
    private volatile List<HiddenZone> hiddenZones = List.of();
    private final Path optOutPath;

    public PrivacyFilter(Path optOutPath, List<HiddenZone> hiddenZones) {
        this.optOutPath = optOutPath;
        this.hiddenZones = hiddenZones == null ? List.of() : List.copyOf(hiddenZones);
    }

    public void setHiddenZones(List<HiddenZone> zones) {
        this.hiddenZones = zones == null ? List.of() : List.copyOf(zones);
    }

    public List<HiddenZone> getHiddenZones() {
        return hiddenZones;
    }

    public boolean setOptOut(UUID uuid, boolean hidden) {
        boolean changed = hidden ? optedOut.add(uuid) : optedOut.remove(uuid);
        if (changed) {
            saveOptOut();
        }
        return changed;
    }

    public boolean isOptedOut(UUID uuid) {
        return optedOut.contains(uuid);
    }

    public boolean isVisible(
        UUID uuid,
        String dimension,
        int blockX,
        int blockZ,
        boolean authenticated,
        boolean vanished,
        boolean sneaking
    ) {
        if (!authenticated || vanished || sneaking || optedOut.contains(uuid)) {
            return false;
        }
        for (HiddenZone zone : hiddenZones) {
            if (zone.contains(dimension, blockX, blockZ)) {
                return false;
            }
        }
        return true;
    }

    public boolean isPlayerVisible(ServerPlayer player) {
        return isVisible(
            player.getUUID(),
            player.level().dimension().identifier().toString(),
            player.getBlockX(),
            player.getBlockZ(),
            isEasyAuthAuthenticated(player),
            isVanished(player),
            player.isShiftKeyDown()
        );
    }

    public static boolean isEasyAuthAuthenticated(Object player) {
        if (PLAYER_AUTH_CLASS == null || !PLAYER_AUTH_CLASS.isInstance(player)) {
            return true;
        }
        try {
            boolean authed = (Boolean) IS_AUTHENTICATED.invoke(player);
            if (authed) {
                return true;
            }
            return CAN_SKIP_AUTH != null && (Boolean) CAN_SKIP_AUTH.invoke(player);
        } catch (ReflectiveOperationException e) {
            return false;
        }
    }

    public static boolean isVanished(Object entity) {
        if (VANISH_IS_VANISHED == null || entity == null) {
            return false;
        }
        try {
            return (Boolean) VANISH_IS_VANISHED.invoke(null, entity);
        } catch (ReflectiveOperationException e) {
            return false;
        }
    }

    public void loadOptOut() {
        if (optOutPath == null || !Files.isRegularFile(optOutPath)) {
            return;
        }
        try {
            String raw = Files.readString(optOutPath, StandardCharsets.UTF_8);
            JsonElement el = JsonParser.parseString(raw);
            if (!el.isJsonArray()) {
                return;
            }
            optedOut.clear();
            for (JsonElement item : el.getAsJsonArray()) {
                if (item.isJsonPrimitive()) {
                    try {
                        optedOut.add(UUID.fromString(item.getAsString()));
                    } catch (IllegalArgumentException ignored) {
                    }
                }
            }
        } catch (IOException | RuntimeException ignored) {
        }
    }

    public synchronized void saveOptOut() {
        if (optOutPath == null) {
            return;
        }
        try {
            if (optOutPath.getParent() != null) {
                Files.createDirectories(optOutPath.getParent());
            }
            JsonArray arr = new JsonArray();
            optedOut.stream().map(UUID::toString).sorted().forEach(arr::add);
            Files.writeString(optOutPath, GSON.toJson(arr), StandardCharsets.UTF_8);
        } catch (IOException ignored) {
        }
    }

    public static List<HiddenZone> loadHiddenZones(Path path) {
        if (path == null || !Files.isRegularFile(path)) {
            return List.of();
        }
        try {
            String raw = Files.readString(path, StandardCharsets.UTF_8);
            JsonElement el = JsonParser.parseString(raw);
            if (!el.isJsonArray()) {
                return List.of();
            }
            List<HiddenZone> out = new ArrayList<>();
            for (JsonElement item : el.getAsJsonArray()) {
                if (!item.isJsonObject()) continue;
                JsonObject obj = item.getAsJsonObject();
                if (!obj.has("dimension")) continue;
                out.add(new HiddenZone(
                    obj.get("dimension").getAsString(),
                    obj.get("min_x").getAsInt(),
                    obj.get("max_x").getAsInt(),
                    obj.get("min_z").getAsInt(),
                    obj.get("max_z").getAsInt()
                ));
            }
            return List.copyOf(out);
        } catch (IOException | RuntimeException ignored) {
            return List.of();
        }
    }
}

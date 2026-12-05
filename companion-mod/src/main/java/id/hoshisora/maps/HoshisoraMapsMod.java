package id.hoshisora.maps;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.context.CommandContext;
import net.fabricmc.api.DedicatedServerModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.permissions.Permissions;
import net.minecraft.world.level.border.WorldBorder;
import net.minecraft.world.level.storage.LevelResource;
import net.minecraft.world.phys.Vec3;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Entrypoint for Hoshisora Maps Companion (MC 26.2 Fabric server mod).
 */
public final class HoshisoraMapsMod implements DedicatedServerModInitializer {
    private static final Logger LOGGER = LoggerFactory.getLogger("hoshisora-maps-companion");
    private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().create();
    private static final Gson PRETTY_GSON = new GsonBuilder().disableHtmlEscaping().setPrettyPrinting().create();

    private PrivacyFilter privacyFilter;
    private LiveSocketClient liveClient;
    private Path markersPath;
    private final Map<String, JsonObject> markers = new LinkedHashMap<>();
    private final AtomicLong markersRevision = new AtomicLong(0);

    @Override
    public void onInitializeServer() {
        ServerLifecycleEvents.SERVER_STARTED.register(this::onServerStarted);
        ServerTickEvents.END_SERVER_TICK.register(this::onEndTick);
        ServerLifecycleEvents.SERVER_STOPPING.register(server -> {
            if (liveClient != null) {
                liveClient.stop();
            }
        });
        CommandRegistrationCallback.EVENT.register((dispatcher, registryAccess, environment) ->
            registerCommands(dispatcher)
        );
    }

    private void onServerStarted(MinecraftServer server) {
        Path worldRoot = server.getWorldPath(LevelResource.ROOT);
        List<PrivacyFilter.HiddenZone> zones = PrivacyFilter.loadHiddenZones(
            worldRoot.resolve("hoshisora-maps-hidden-zones.json")
        );
        privacyFilter = new PrivacyFilter(worldRoot.resolve("hoshisora-maps-optout.json"), zones);
        privacyFilter.loadOptOut();

        markersPath = worldRoot.resolve("hoshisora-maps-markers.json");
        loadMarkers();

        ManifestExporter.export(server, LOGGER);

        String helloJson = buildHelloJson(server);
        liveClient = new LiveSocketClient(helloJson, LOGGER);
        liveClient.start();
    }

    private void onEndTick(MinecraftServer server) {
        if (liveClient == null || privacyFilter == null || server.getTickCount() % 20 != 0) {
            return;
        }
        JsonArray playersArr = new JsonArray();
        for (ServerPlayer player : server.getPlayerList().getPlayers()) {
            if (!privacyFilter.isPlayerVisible(player)) {
                continue;
            }
            JsonObject p = new JsonObject();
            p.addProperty("uuid", player.getUUID().toString());
            p.addProperty("name", player.getScoreboardName());
            p.addProperty("dimension", player.level().dimension().identifier().toString());
            p.addProperty("x", (float) player.getX());
            p.addProperty("y", (float) player.getY());
            p.addProperty("z", (float) player.getZ());
            p.addProperty("yaw", player.getYRot());
            p.addProperty("pitch", player.getXRot());
            String skinHash = SkinExtractor.extractFromProfile(player.getGameProfile());
            if (skinHash != null) {
                p.addProperty("skin_hash", skinHash);
            }
            playersArr.add(p);
        }

        JsonObject snapshot = new JsonObject();
        snapshot.addProperty("type", "tick_snapshot");
        snapshot.addProperty("tick", (long) server.getTickCount());
        snapshot.add("players", playersArr);
        snapshot.addProperty("markers_revision", markersRevision.get());
        liveClient.offerSnapshot(GSON.toJson(snapshot));
    }

    private static String buildHelloJson(MinecraftServer server) {
        WorldBorder border = server.overworld().getWorldBorder();
        JsonObject wb = new JsonObject();
        wb.addProperty("center_x", border.getCenterX());
        wb.addProperty("center_z", border.getCenterZ());
        wb.addProperty("size", border.getSize());

        BlockPos spawnPos = server.getRespawnData().pos();
        JsonObject spawn = new JsonObject();
        spawn.addProperty("x", spawnPos.getX());
        spawn.addProperty("y", spawnPos.getY());
        spawn.addProperty("z", spawnPos.getZ());

        JsonObject hello = new JsonObject();
        hello.addProperty("type", "hello");
        hello.addProperty("protocol_version", 1);
        hello.add("world_border", wb);
        hello.add("spawn", spawn);
        return GSON.toJson(hello);
    }

    private void registerCommands(com.mojang.brigadier.CommandDispatcher<CommandSourceStack> dispatcher) {
        dispatcher.register(Commands.literal("map")
            .then(Commands.literal("hide").executes(ctx -> setOptOut(ctx, true)))
            .then(Commands.literal("show").executes(ctx -> setOptOut(ctx, false)))
            .then(Commands.literal("marker")
                .then(Commands.literal("add")
                    .requires(src -> src.permissions().hasPermission(Permissions.COMMANDS_GAMEMASTER))
                    .then(Commands.argument("id", StringArgumentType.word())
                        .then(Commands.argument("label", StringArgumentType.greedyString())
                            .executes(this::addMarker))))
                .then(Commands.literal("remove")
                    .requires(src -> src.permissions().hasPermission(Permissions.COMMANDS_GAMEMASTER))
                    .then(Commands.argument("id", StringArgumentType.word())
                        .executes(this::removeMarker)))
                .then(Commands.literal("style")
                    .requires(src -> src.permissions().hasPermission(Permissions.COMMANDS_GAMEMASTER))
                    .then(Commands.argument("id", StringArgumentType.word())
                        .then(Commands.argument("category", StringArgumentType.word())
                            .executes(ctx -> styleMarker(ctx, false))
                            .then(Commands.argument("color", StringArgumentType.word())
                                .executes(ctx -> styleMarker(ctx, true))))))
                .then(Commands.literal("list").executes(this::listMarkers))));
    }

    private int setOptOut(CommandContext<CommandSourceStack> ctx, boolean hide) {
        ServerPlayer player = ctx.getSource().getPlayer();
        if (player == null) {
            ctx.getSource().sendFailure(Component.literal("Only players can use /map " + (hide ? "hide" : "show")));
            return 0;
        }
        if (privacyFilter == null) {
            return 0;
        }
        privacyFilter.setOptOut(player.getUUID(), hide);
        ctx.getSource().sendSuccess(
            () -> Component.literal(hide
                ? "You are now hidden on Hoshisora Maps."
                : "You are now visible on Hoshisora Maps (unless sneaking, vanished, or in a hidden zone)."),
            false
        );
        return 1;
    }

    private int addMarker(CommandContext<CommandSourceStack> ctx) {
        String id = StringArgumentType.getString(ctx, "id");
        String label = StringArgumentType.getString(ctx, "label");
        CommandSourceStack src = ctx.getSource();
        Vec3 pos = src.getPosition();
        String dim = src.getLevel().dimension().identifier().toString();

        JsonObject marker = new JsonObject();
        marker.addProperty("id", id);
        marker.addProperty("label", label);
        marker.addProperty("dimension", dim);
        marker.addProperty("x", Math.round(pos.x * 100.0) / 100.0);
        marker.addProperty("y", Math.round(pos.y * 100.0) / 100.0);
        marker.addProperty("z", Math.round(pos.z * 100.0) / 100.0);
        marker.addProperty("kind", "pin");
        marker.addProperty("category", "general");

        synchronized (markers) {
            JsonObject existing = markers.get(id);
            if (existing != null) {
                if (existing.has("category") && existing.get("category").isJsonPrimitive()) {
                    String cat = existing.get("category").getAsString().trim();
                    if (!cat.isEmpty()) {
                        marker.addProperty("category", cat);
                    }
                }
                if (existing.has("color") && existing.get("color").isJsonPrimitive()) {
                    String validColor = validateHexColor(existing.get("color").getAsString());
                    if (validColor != null) {
                        marker.addProperty("color", validColor);
                    }
                }
            }
            markers.put(id, marker);
            saveMarkers();
        }
        markersRevision.incrementAndGet();
        src.sendSuccess(() -> Component.literal("Added map marker '" + id + "' (" + label + ")"), true);
        return 1;
    }

    static String validateHexColor(String raw) {
        if (raw == null) {
            return null;
        }
        String s = raw.trim();
        if (s.length() != 7 || s.charAt(0) != '#') {
            return null;
        }
        for (int i = 1; i < 7; i++) {
            char c = s.charAt(i);
            boolean hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            if (!hex) {
                return null;
            }
        }
        return s.toLowerCase(Locale.ROOT);
    }

    private int styleMarker(CommandContext<CommandSourceStack> ctx, boolean hasColor) {
        String id = StringArgumentType.getString(ctx, "id");
        String category = StringArgumentType.getString(ctx, "category").trim();
        if (category.isEmpty() || category.length() > 32) {
            ctx.getSource().sendFailure(Component.literal("Marker category must be 1..32 characters."));
            return 0;
        }

        String normalizedColor = null;
        boolean clearColor = false;
        if (hasColor) {
            String rawColor = StringArgumentType.getString(ctx, "color").trim();
            if ("none".equalsIgnoreCase(rawColor) || "clear".equalsIgnoreCase(rawColor)) {
                clearColor = true;
            } else {
                normalizedColor = validateHexColor(rawColor);
                if (normalizedColor == null) {
                    ctx.getSource().sendFailure(Component.literal("Invalid color '" + rawColor + "' (expected #RRGGBB or 'clear')."));
                    return 0;
                }
            }
        }

        synchronized (markers) {
            JsonObject marker = markers.get(id);
            if (marker == null) {
                ctx.getSource().sendFailure(Component.literal("Marker not found: " + id));
                return 0;
            }
            marker.addProperty("category", category);
            if (clearColor) {
                marker.remove("color");
            } else if (normalizedColor != null) {
                marker.addProperty("color", normalizedColor);
            }
            saveMarkers();
        }
        markersRevision.incrementAndGet();
        String msg = hasColor
            ? "Updated marker '" + id + "' style (category=" + category + (clearColor ? ", color cleared)" : ", color=" + normalizedColor + ")")
            : "Updated marker '" + id + "' category to '" + category + "'";
        ctx.getSource().sendSuccess(() -> Component.literal(msg), true);
        return 1;
    }

    private int removeMarker(CommandContext<CommandSourceStack> ctx) {
        String id = StringArgumentType.getString(ctx, "id");
        boolean removed;
        synchronized (markers) {
            removed = markers.remove(id) != null;
            if (removed) {
                saveMarkers();
            }
        }
        if (!removed) {
            ctx.getSource().sendFailure(Component.literal("Marker not found: " + id));
            return 0;
        }
        markersRevision.incrementAndGet();
        ctx.getSource().sendSuccess(() -> Component.literal("Removed map marker '" + id + "'"), true);
        return 1;
    }

    private int listMarkers(CommandContext<CommandSourceStack> ctx) {
        synchronized (markers) {
            if (markers.isEmpty()) {
                ctx.getSource().sendSuccess(() -> Component.literal("No public map markers."), false);
                return 1;
            }
            StringBuilder sb = new StringBuilder("Map markers (" + markers.size() + "):");
            for (JsonObject m : markers.values()) {
                sb.append("\n- ")
                    .append(m.get("id").getAsString())
                    .append(": ")
                    .append(m.get("label").getAsString())
                    .append(" [")
                    .append(m.get("dimension").getAsString())
                    .append(" @ ")
                    .append(m.get("x").getAsInt()).append(", ")
                    .append(m.get("y").getAsInt()).append(", ")
                    .append(m.get("z").getAsInt()).append("]");
            }
            String msg = sb.toString();
            ctx.getSource().sendSuccess(() -> Component.literal(msg), false);
            return markers.size();
        }
    }

    private void loadMarkers() {
        if (markersPath == null || !Files.isRegularFile(markersPath)) {
            return;
        }
        try {
            String raw = Files.readString(markersPath, StandardCharsets.UTF_8);
            JsonElement el = JsonParser.parseString(raw);
            if (!el.isJsonArray()) {
                return;
            }
            synchronized (markers) {
                markers.clear();
                for (JsonElement item : el.getAsJsonArray()) {
                    if (item.isJsonObject() && item.getAsJsonObject().has("id")) {
                        JsonObject obj = item.getAsJsonObject();
                        String cat = obj.has("category") && obj.get("category").isJsonPrimitive()
                            ? obj.get("category").getAsString().trim()
                            : "";
                        obj.addProperty("category", cat.isEmpty() ? "general" : cat);
                        if (obj.has("color")) {
                            String validColor = obj.get("color").isJsonPrimitive()
                                ? validateHexColor(obj.get("color").getAsString())
                                : null;
                            if (validColor != null) {
                                obj.addProperty("color", validColor);
                            } else {
                                obj.remove("color");
                            }
                        }
                        markers.put(obj.get("id").getAsString(), obj);
                    }
                }
            }
        } catch (IOException | RuntimeException e) {
            LOGGER.warn("[hoshisora-maps] Failed to read markers from {}", markersPath, e);
        }
    }

    private void saveMarkers() {
        if (markersPath == null) {
            return;
        }
        try {
            if (markersPath.getParent() != null) {
                Files.createDirectories(markersPath.getParent());
            }
            JsonArray arr = new JsonArray();
            for (JsonObject m : markers.values()) {
                arr.add(m);
            }
            Files.writeString(markersPath, PRETTY_GSON.toJson(arr), StandardCharsets.UTF_8);
        } catch (IOException e) {
            LOGGER.error("[hoshisora-maps] Failed to save markers to {}", markersPath, e);
        }
    }
}

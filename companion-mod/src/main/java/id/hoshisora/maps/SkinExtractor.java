package id.hoshisora.maps;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.authlib.GameProfile;
import com.mojang.authlib.properties.Property;

import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.Collection;

/**
 * Extracts the trailing skin texture hash from a player's Base64 {@code textures} property.
 * Supports Mojang, SkinRestorer, and Ely.by texture URLs without network calls.
 */
public final class SkinExtractor {
    private SkinExtractor() {}

    public static String extractFromProfile(GameProfile profile) {
        if (profile == null || profile.properties() == null) {
            return null;
        }
        Collection<Property> textures = profile.properties().get("textures");
        if (textures == null || textures.isEmpty()) {
            return null;
        }
        for (Property prop : textures) {
            String hash = extractFromBase64(prop.value());
            if (hash != null) {
                return hash;
            }
        }
        return null;
    }

    public static String extractFromBase64(String base64Value) {
        if (base64Value == null || base64Value.isBlank()) {
            return null;
        }
        try {
            byte[] decoded;
            String trimmed = base64Value.trim();
            try {
                decoded = Base64.getDecoder().decode(trimmed);
            } catch (IllegalArgumentException e) {
                decoded = Base64.getUrlDecoder().decode(trimmed);
            }
            String json = new String(decoded, StandardCharsets.UTF_8);
            JsonElement rootEl = JsonParser.parseString(json);
            if (!rootEl.isJsonObject()) {
                return null;
            }
            JsonObject root = rootEl.getAsJsonObject();
            JsonObject textures = getObject(root, "textures");
            if (textures == null) {
                return null;
            }
            JsonObject skin = getObject(textures, "SKIN");
            if (skin == null || !skin.has("url") || !skin.get("url").isJsonPrimitive()) {
                return null;
            }
            return extractHashFromUrl(skin.get("url").getAsString());
        } catch (RuntimeException e) {
            return null;
        }
    }

    public static String extractHashFromUrl(String rawUrl) {
        if (rawUrl == null || rawUrl.isBlank()) {
            return null;
        }
        try {
            String path = URI.create(rawUrl.trim()).getPath();
            if (path == null || path.isEmpty()) {
                return null;
            }
            while (path.endsWith("/")) {
                path = path.substring(0, path.length() - 1);
            }
            int slash = path.lastIndexOf('/');
            String last = slash >= 0 ? path.substring(slash + 1) : path;
            if (last.endsWith(".png")) {
                last = last.substring(0, last.length() - 4);
            }
            return last.isEmpty() ? null : last;
        } catch (RuntimeException e) {
            return null;
        }
    }

    private static JsonObject getObject(JsonObject parent, String key) {
        JsonElement el = parent.get(key);
        return el != null && el.isJsonObject() ? el.getAsJsonObject() : null;
    }
}

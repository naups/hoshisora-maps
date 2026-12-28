package id.hoshisora.maps;

import com.google.common.collect.LinkedHashMultimap;
import com.google.common.collect.Multimap;
import com.mojang.authlib.GameProfile;
import com.mojang.authlib.properties.Property;
import com.mojang.authlib.properties.PropertyMap;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.UUID;
import java.util.function.Function;

public final class CompanionTests {
    public static void main(String[] args) throws IOException {
        testSkinExtractorMojangAndProviders();
        testSkinExtractorGameProfile();
        testSkinExtractorInvalidInputs();
        testPrivacyFilterAllFiveRules();
        testPrivacyFilterOptOutPersistence();
        testPrivacyFilterReflectionSafety();
        testMarkerHexColorValidation();
        testManifestStateSelection();
        System.out.println("All companion-mod unit tests passed.");
    }

    private static String encodeTexturesJson(String url) {
        String json = "{\"textures\":{\"SKIN\":{\"url\":\"" + url + "\"}}}";
        return Base64.getEncoder().encodeToString(json.getBytes(StandardCharsets.UTF_8));
    }

    private static void testSkinExtractorMojangAndProviders() {
        String mojangHash = "3b60a1f6d562f52aaebbf1434f1ef147933a3feea756c0d3b66f28a391b7b4c";
        assert Objects.equals(
            SkinExtractor.extractFromBase64(encodeTexturesJson("http://textures.minecraft.net/texture/" + mojangHash)),
            mojangHash
        );

        String restorerHash = "9f12c34a56b78d90e12f34567890abcdef1234567890abcdef1234567890abcd";
        assert Objects.equals(
            SkinExtractor.extractFromBase64(encodeTexturesJson("https://textures.minecraft.net/texture/" + restorerHash + "/")),
            restorerHash
        );

        String elyHash = "elyby_skin_hash_42";
        assert Objects.equals(
            SkinExtractor.extractFromBase64(encodeTexturesJson("http://skinsystem.ely.by/textures/" + elyHash + "?v=2")),
            elyHash
        );
    }

    private static void testSkinExtractorGameProfile() {
        UUID uuid = UUID.randomUUID();
        String expected = "abcdef0123456789";
        Multimap<String, Property> map = LinkedHashMultimap.create();
        map.put("textures", new Property("textures", encodeTexturesJson("https://textures.minecraft.net/texture/" + expected)));
        GameProfile profile = new GameProfile(uuid, "Nnaup", new PropertyMap(map));

        assert Objects.equals(SkinExtractor.extractFromProfile(profile), expected);
    }

    private static void testSkinExtractorInvalidInputs() {
        assert SkinExtractor.extractFromBase64(null) == null;
        assert SkinExtractor.extractFromBase64("   ") == null;
        assert SkinExtractor.extractFromBase64("not-valid-base64!!!") == null;
        assert SkinExtractor.extractFromBase64(
            Base64.getEncoder().encodeToString("{\"textures\":{}}".getBytes(StandardCharsets.UTF_8))
        ) == null;
        assert SkinExtractor.extractFromProfile(null) == null;
    }

    private static void testPrivacyFilterAllFiveRules() {
        UUID playerId = UUID.fromString("11223344-5566-7788-9900-aabbccddeeff");
        PrivacyFilter filter = new PrivacyFilter(
            null,
            List.of(new PrivacyFilter.HiddenZone("minecraft:overworld", 120, 100, -32, -16))
        );

        // Baseline pass-through: visible
        assert filter.isVisible(playerId, "minecraft:overworld", 0, 64, true, false, false);

        // Rule 1: unauthenticated EasyAuth
        assert !filter.isVisible(playerId, "minecraft:overworld", 0, 64, false, false, false);

        // Rule 2: vanished
        assert !filter.isVisible(playerId, "minecraft:overworld", 0, 64, true, true, false);

        // Rule 3: sneaking
        assert !filter.isVisible(playerId, "minecraft:overworld", 0, 64, true, false, true);

        // Rule 4: hidden zone (inclusive bounds even with swapped min/max)
        assert !filter.isVisible(playerId, "minecraft:overworld", 100, -32, true, false, false);
        assert !filter.isVisible(playerId, "minecraft:overworld", 120, -16, true, false, false);
        assert filter.isVisible(playerId, "minecraft:overworld", 121, -16, true, false, false);
        assert filter.isVisible(playerId, "minecraft:the_nether", 110, -20, true, false, false);

        // Rule 5: /map hide opt-out & /map show restore
        filter.setOptOut(playerId, true);
        assert !filter.isVisible(playerId, "minecraft:overworld", 0, 64, true, false, false);
        filter.setOptOut(playerId, false);
        assert filter.isVisible(playerId, "minecraft:overworld", 0, 64, true, false, false);
    }

    private static void testPrivacyFilterOptOutPersistence() throws IOException {
        Path tempDir = Files.createTempDirectory("hoshisora-optout-test");
        Path optOutFile = tempDir.resolve("hoshisora-maps-optout.json");
        UUID p1 = UUID.fromString("00000000-0000-0000-0000-000000000001");
        UUID p2 = UUID.fromString("00000000-0000-0000-0000-000000000002");

        try {
            PrivacyFilter first = new PrivacyFilter(optOutFile, List.of());
            first.setOptOut(p1, true);
            first.setOptOut(p2, true);
            first.setOptOut(p2, false);

            PrivacyFilter reloaded = new PrivacyFilter(optOutFile, List.of());
            reloaded.loadOptOut();
            assert reloaded.isOptedOut(p1);
            assert !reloaded.isOptedOut(p2);
            assert !reloaded.isVisible(p1, "minecraft:overworld", 0, 0, true, false, false);
            assert reloaded.isVisible(p2, "minecraft:overworld", 0, 0, true, false, false);
        } finally {
            Files.deleteIfExists(optOutFile);
            Files.deleteIfExists(tempDir);
        }
    }

    private static void testPrivacyFilterReflectionSafety() {
        Object nonPlayer = new Object();
        assert PrivacyFilter.isEasyAuthAuthenticated(nonPlayer);
        assert !PrivacyFilter.isVanished(nonPlayer);
        assert !PrivacyFilter.isVanished(null);
    }

    private static void testMarkerHexColorValidation() {
        assert Objects.equals(HoshisoraMapsMod.validateHexColor("#38BDF8"), "#38bdf8");
        assert Objects.equals(HoshisoraMapsMod.validateHexColor(" #00ffaa "), "#00ffaa");
        assert HoshisoraMapsMod.validateHexColor("38bdf8") == null;
        assert HoshisoraMapsMod.validateHexColor("#12345") == null;
        assert HoshisoraMapsMod.validateHexColor("#12345g") == null;
        assert HoshisoraMapsMod.validateHexColor(null) == null;
    }

    private static void testManifestStateSelection() {
        Function<String, List<String>> geometric = state -> {
            List<String> values = new ArrayList<>();
            for (String prop : state.split(",")) {
                if (prop.startsWith("facing=") || prop.startsWith("half=") || prop.startsWith("shape=")) {
                    values.add(prop);
                }
            }
            values.sort(Comparator.naturalOrder());
            return values;
        };

        String[] facings = {"north", "south", "west", "east"};
        String[] halves = {"top", "bottom"};
        String[] shapes = {"straight", "inner_left", "inner_right", "outer_left", "outer_right"};
        List<String> stairs = new ArrayList<>();
        for (String facing : facings) {
            for (String half : halves) {
                for (String shape : shapes) {
                    for (String waterlogged : new String[]{"true", "false"}) {
                        stairs.add("facing=" + facing + ",half=" + half + ",shape=" + shape + ",waterlogged=" + waterlogged);
                    }
                }
            }
        }
        String stairsDefault = "facing=north,half=bottom,shape=straight,waterlogged=false";
        assert stairs.contains(stairsDefault);

        List<String> selectedStairs = ManifestExporter.selectStates(stairs, stairsDefault, geometric);
        assert selectedStairs.size() == 64;
        assert selectedStairs.get(0).equals(stairsDefault);
        assert new HashSet<>(selectedStairs).size() == selectedStairs.size();
        Set<List<String>> selectedTuples = new HashSet<>();
        for (String state : selectedStairs) {
            selectedTuples.add(geometric.apply(state));
        }
        for (String facing : facings) {
            for (String half : halves) {
                for (String shape : shapes) {
                    List<String> tuple = new ArrayList<>(List.of("facing=" + facing, "half=" + half, "shape=" + shape));
                    tuple.sort(Comparator.naturalOrder());
                    assert selectedTuples.contains(tuple);
                }
            }
        }

        List<String> notes = new ArrayList<>();
        for (int i = 0; i < 1350; i++) {
            notes.add("note=" + i);
        }
        List<String> selectedNotes = ManifestExporter.selectStates(notes, notes.get(0), state -> List.of());
        assert selectedNotes.size() == 64;
        assert selectedNotes.get(0).equals(notes.get(0));
        assert new HashSet<>(selectedNotes).size() == selectedNotes.size();

        List<String> combinations = new ArrayList<>();
        for (int i = 0; i < 9; i++) {
            for (int j = 0; j < 9; j++) {
                for (int k = 0; k < 9; k++) {
                    combinations.add("facing=" + i + ",half=" + j + ",shape=" + k);
                }
            }
        }
        List<String> selectedCombinations = ManifestExporter.selectStates(combinations, combinations.get(0), geometric);
        assert selectedCombinations.size() == 128;
        assert selectedCombinations.get(0).equals(combinations.get(0));
        assert new HashSet<>(selectedCombinations).size() == selectedCombinations.size();
    }
}

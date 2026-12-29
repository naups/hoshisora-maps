package id.hoshisora.maps;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;
import com.mojang.datafixers.util.Either;
import eu.pb4.polymer.blocks.api.MultiPolymerBlockModel;
import eu.pb4.polymer.blocks.api.PolymerBlockModel;
import eu.pb4.polymer.blocks.impl.PolymerBlocksInternal;
import eu.pb4.polymer.core.api.block.PolymerBlock;
import eu.pb4.polymer.core.api.block.PolymerBlockUtils;
import eu.pb4.polymer.virtualentity.api.BlockWithElementHolder;
import eu.pb4.polymer.virtualentity.api.ElementHolder;
import eu.pb4.polymer.virtualentity.api.elements.ItemDisplayElement;
import eu.pb4.polymer.virtualentity.api.elements.VirtualElement;
import net.fabricmc.fabric.api.networking.v1.context.PacketContext;
import net.minecraft.core.BlockPos;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.EmptyBlockGetter;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.BlockStateProperties;
import net.minecraft.world.level.block.state.properties.Property;
import net.minecraft.world.level.storage.LevelResource;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.shapes.VoxelShape;
import org.slf4j.Logger;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;

/**
 * Exports {@code world/hoshisora-maps-manifest.json} matching {@code BlockAppearanceManifest}.
 */
public final class ManifestExporter {
    private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().create();
    private static final int VANILLA_STATE_THRESHOLD = 64;
    private static final int SELECTED_STATE_CAP = 64;
    private static final int MAX_SELECTED_STATES = 128;
    private static final Set<String> GEOMETRIC_PROPS = Set.of(
        "axis", "facing", "part", "half", "shape", "type", "pointing", "axis_along_first"
    );

    private ManifestExporter() {}

    public static void export(MinecraftServer server, Logger logger) {
        long startNs = System.nanoTime();
        Path worldRoot = server.getWorldPath(LevelResource.ROOT);
        Path target = worldRoot.resolve("hoshisora-maps-manifest.json");
        Path temp = worldRoot.resolve("hoshisora-maps-manifest.json.tmp");

        ServerLevel overworld = server.overworld();
        PacketContext ctx = PacketContext.get();
        Map<BlockState, Either<PolymerBlockModel[], MultiPolymerBlockModel>> polymerModels = PolymerBlocksInternal.modelMap;

        JsonObject blocksJson = new JsonObject();
        int blockCount = 0;
        int stateCount = 0;

        for (Block block : BuiltInRegistries.BLOCK) {
            Identifier blockId = BuiltInRegistries.BLOCK.getKey(block);
            boolean isPolymer = block instanceof PolymerBlock;
            List<BlockState> states = selectStates(block, isPolymer);
            blockCount++;

            for (BlockState state : states) {
                String canonicalKey = formatStateKey(blockId, state);
                JsonObject entry = buildEntry(block, blockId, state, overworld, ctx, polymerModels);
                blocksJson.add(canonicalKey, entry);
                stateCount++;
            }
        }

        String mcVersion = server.getServerVersion();
        JsonObject root = new JsonObject();
        root.addProperty("schema_version", 1);
        root.addProperty("mc_version", (mcVersion != null && !mcVersion.isBlank()) ? mcVersion : "unknown");
        root.addProperty("generated_at", Instant.now().getEpochSecond());
        root.addProperty("block_count", blockCount);
        root.addProperty("state_count", stateCount);
        root.add("blocks", blocksJson);

        try {
            Files.createDirectories(worldRoot);
            try (BufferedWriter writer = Files.newBufferedWriter(temp, StandardCharsets.UTF_8)) {
                GSON.toJson(root, writer);
            }
            try {
                Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (IOException ignored) {
                Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING);
            }
            long elapsedMs = (System.nanoTime() - startNs) / 1_000_000L;
            logger.info("[hoshisora-maps] Exported {} blockstates across {} blocks to {} in {} ms",
                stateCount, blockCount, target, elapsedMs);
        } catch (IOException e) {
            logger.error("[hoshisora-maps] Failed to write block appearance manifest to {}", target, e);
        }
    }

    private static List<BlockState> selectStates(Block block, boolean isPolymer) {
        List<BlockState> all = block.getStateDefinition().getPossibleStates();
        if (isPolymer || all.size() <= VANILLA_STATE_THRESHOLD) {
            return all;
        }
        return selectStates(all, block.defaultBlockState(), ManifestExporter::geometricValues);
    }

    static <T> List<T> selectStates(List<T> all, T def, Function<T, List<String>> geometricValues) {
        List<T> selected = new ArrayList<>(SELECTED_STATE_CAP);
        Set<T> selectedSet = new HashSet<>();
        Set<List<String>> seenTuples = new HashSet<>();
        Set<String> seenValues = new HashSet<>();

        selected.add(def);
        selectedSet.add(def);
        List<String> defTuple = geometricValues.apply(def);
        seenTuples.add(defTuple);
        seenValues.addAll(defTuple);

        // Cover every distinct geometric property value before combination diversity.
        for (T candidate : all) {
            if (selected.size() >= MAX_SELECTED_STATES) {
                break;
            }
            if (selectedSet.contains(candidate)) {
                continue;
            }
            List<String> tuple = geometricValues.apply(candidate);
            if (!seenValues.containsAll(tuple)) {
                selected.add(candidate);
                selectedSet.add(candidate);
                seenTuples.add(tuple);
                seenValues.addAll(tuple);
            }
        }

        // Keep each distinct geometric tuple up to the bounded manifold cap.
        for (T candidate : all) {
            if (selected.size() >= MAX_SELECTED_STATES) {
                break;
            }
            if (selectedSet.contains(candidate)) {
                continue;
            }
            List<String> tuple = geometricValues.apply(candidate);
            if (seenTuples.add(tuple)) {
                selected.add(candidate);
                selectedSet.add(candidate);
            }
        }

        // Fill remaining slots with arbitrary non-geometric variants.
        if (selected.size() < SELECTED_STATE_CAP) {
            for (T candidate : all) {
                if (selected.size() >= SELECTED_STATE_CAP) {
                    break;
                }
                if (selectedSet.add(candidate)) {
                    selected.add(candidate);
                }
            }
        }
        return selected;
    }

    private static List<String> geometricValues(BlockState state) {
        return state.getValues()
            .filter(v -> GEOMETRIC_PROPS.contains(v.property().getName()))
            .sorted(Comparator.comparing(v -> v.property().getName()))
            .map(v -> v.property().getName() + "=" + v.valueName())
            .toList();
    }

    private static JsonObject buildEntry(
        Block block,
        Identifier blockId,
        BlockState state,
        ServerLevel overworld,
        PacketContext ctx,
        Map<BlockState, Either<PolymerBlockModel[], MultiPolymerBlockModel>> polymerModels
    ) {
        BlockState clientState = state;
        try {
            BlockState mapped = PolymerBlockUtils.getPolymerBlockState(state, ctx);
            if (mapped != null) {
                clientState = mapped;
            }
        } catch (Throwable ignored) {
        }

        BlockWithElementHolder holderProvider = null;
        try {
            holderProvider = BlockWithElementHolder.get(state);
        } catch (Throwable ignored) {
        }

        Identifier clientBlockId = BuiltInRegistries.BLOCK.getKey(clientState.getBlock());
        String polymerModelId = extractPolymerModelId(clientState, polymerModels);

        String visualKind;
        String modelId = polymerModelId;
        if (holderProvider != null) {
            visualKind = "display_entity";
            if (modelId == null) {
                modelId = extractDisplayEntityModel(holderProvider, overworld, state);
            }
        } else if (block instanceof PolymerBlock || polymerModelId != null || !clientBlockId.equals(blockId)) {
            visualKind = "polymer_block";
        } else {
            visualKind = "vanilla";
        }

        if (modelId == null && !"vanilla".equals(visualKind)) {
            modelId = blockId.getNamespace() + ":block/" + blockId.getPath();
        }

        JsonObject entry = new JsonObject();
        entry.addProperty("visual_kind", visualKind);
        entry.addProperty("client_blockstate", formatStateKey(clientBlockId, clientState));
        if (modelId != null) {
            entry.addProperty("model_id", modelId);
        } else {
            entry.add("model_id", com.google.gson.JsonNull.INSTANCE);
        }
        entry.add("textures", new JsonObject());
        entry.addProperty("tint", detectTint(blockId));
        entry.addProperty("light_emission", Math.clamp(state.getLightEmission(), 0, 15));
        entry.addProperty("opaque", state.canOcclude());
        entry.addProperty(
            "waterlogged",
            state.hasProperty(BlockStateProperties.WATERLOGGED)
                && state.getValue(BlockStateProperties.WATERLOGGED)
        );
        try {
            RenderShape shapeType = state.getRenderShape();
            entry.addProperty("render_shape", shapeType.name());
            if (!state.getFluidState().isEmpty() && shapeType == RenderShape.INVISIBLE) {
                entry.addProperty("is_fluid", true);
            }
            if (state == block.defaultBlockState()) {
                entry.addProperty("is_default", true);
            }
            entry.addProperty("is_full_cube", state.isCollisionShapeFullBlock(EmptyBlockGetter.INSTANCE, BlockPos.ZERO));
            VoxelShape shape = state.getShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO);
            var boxes = new com.google.gson.JsonArray();
            if (!shape.isEmpty()) {
                for (AABB box : shape.toAabbs()) {
                    var b = new com.google.gson.JsonArray();
                    b.add(box.minX);
                    b.add(box.minY);
                    b.add(box.minZ);
                    b.add(box.maxX);
                    b.add(box.maxY);
                    b.add(box.maxZ);
                    boxes.add(b);
                }
            }
            entry.add("voxel_bounds", boxes);
        } catch (Throwable ignored) {
            // Exotic mod shapes can throw; the entry stays valid without shape hints.
        }
        return entry;
    }

    private static String extractPolymerModelId(
        BlockState clientState,
        Map<BlockState, Either<PolymerBlockModel[], MultiPolymerBlockModel>> polymerModels
    ) {
        if (polymerModels == null) {
            return null;
        }
        Either<PolymerBlockModel[], MultiPolymerBlockModel> either = polymerModels.get(clientState);
        if (either == null) {
            return null;
        }
        if (either.left().isPresent()) {
            PolymerBlockModel[] models = either.left().get();
            if (models.length > 0 && models[0] != null) {
                return models[0].model().toString();
            }
        }
        if (either.right().isPresent()) {
            MultiPolymerBlockModel multi = either.right().get();
            for (PolymerBlockModel[] arr : multi.models()) {
                if (arr.length > 0 && arr[0] != null) {
                    return arr[0].model().toString();
                }
            }
        }
        return null;
    }

    private static String extractDisplayEntityModel(
        BlockWithElementHolder provider,
        ServerLevel overworld,
        BlockState state
    ) {
        if (overworld == null) {
            return null;
        }
        ElementHolder holder = null;
        try {
            holder = provider.createStaticElementHolder(overworld, BlockPos.ZERO, state, null);
            if (holder == null) {
                holder = provider.createElementHolder(overworld, BlockPos.ZERO, state);
            }
            if (holder == null) {
                return null;
            }
            for (VirtualElement el : holder.getElements()) {
                if (el instanceof ItemDisplayElement itemEl) {
                    ItemStack stack = itemEl.getItem();
                    if (stack != null && !stack.isEmpty()) {
                        Identifier model = stack.get(DataComponents.ITEM_MODEL);
                        if (model != null) {
                            return model.toString();
                        }
                        return BuiltInRegistries.ITEM.getKey(stack.getItem()).toString();
                    }
                }
            }
        } catch (Throwable ignored) {
        } finally {
            if (holder != null) {
                try {
                    holder.destroy();
                } catch (Throwable ignored) {
                }
            }
        }
        return null;
    }

    static String formatStateKey(Identifier blockId, BlockState state) {
        List<Property.Value<?>> values = state.getValues()
            .sorted(Comparator.comparing(v -> v.property().getName()))
            .toList();
        if (values.isEmpty()) {
            return blockId.toString();
        }
        StringBuilder sb = new StringBuilder(blockId.toString()).append('[');
        for (int i = 0; i < values.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            Property.Value<?> v = values.get(i);
            sb.append(v.property().getName()).append('=').append(v.valueName());
        }
        sb.append(']');
        return sb.toString();
    }

    private static String detectTint(Identifier blockId) {
        if (!"minecraft".equals(blockId.getNamespace())) {
            return "none";
        }
        return switch (blockId.getPath()) {
            case "grass_block", "short_grass", "tall_grass", "fern", "large_fern",
                 "sugar_cane", "potted_fern", "pink_petals", "wildflowers", "bush" -> "grass";
            case "oak_leaves", "jungle_leaves", "acacia_leaves", "dark_oak_leaves",
                 "mangrove_leaves", "vine", "lily_pad" -> "foliage";
            case "spruce_leaves" -> "constant:#619961";
            case "birch_leaves" -> "constant:#80A755";
            case "leaf_litter" -> "dry_foliage";
            case "water", "bubble_column", "kelp", "kelp_plant", "seagrass", "tall_seagrass" -> "water";
            default -> "none";
        };
    }
}

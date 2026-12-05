# PanVK Vegetation Sway/Flicker Bug - Pokémon Legends: Z-A

## Problem Statement
- **System driver (Arm proprietary Mali)**: grass/bush sway works, no flicker
- **Eden emulator + same PanVK**: works
- **Paldea-Native + PanVK (Mali-G77 MC9)**: grass/bush **frozen** (no sway) + **flicker**

## Key Finding: Same APK, Same Translator, Different Driver Behavior

The bug is **not** in PanVK itself (Eden proves it works). It's in how Paldea-Native's Vulkan usage interacts with PanVK vs Arm's proprietary driver.

## Root Cause Chain

### 1. Z-A Has No PC Version → Missing Shader Facts
- `shader_facts.tsv` only has 128 compute entries (thread group/shared memory)
- **No texture dimension facts** for vertex/fragment shaders
- Translator (`dmsh_xlate/Program.cs`) defaults **all unknown textures to 2D**

### 2. Vegetation Vertex Shaders Sample Wind Maps
```spirv
// Vegetation vertex shaders (materialtransparent)
65ea8aa65627be6e: 3x ImageSampleExplicitLod (2D, sampled=1)
4ee90228d8302959: 3x ImageSampleExplicitLod (2D, sampled=1)
```
These shaders read wind/sway data from textures via vertex texture fetch.

### 3. Wind Map Texture Is Likely Cube/2DArray
- Actual texture has **6 layers** (cube map faces) and `cube_ok=1`
- Translator declared it **2D** (default, no PC version to correct it)
- SPIR-V: `OpTypeImage dim=2D arrayed=0` → `vkind() returns 0` → expects `VK_IMAGE_VIEW_TYPE_2D`

### 4. Driver Difference in View Creation Permissiveness

| Scenario | Arm Proprietary Driver | PanVK |
|---|---|---|
| Shader declares 2D, texture has 6 layers + cube_ok | **Accepts**, creates compatible view | **Rejects** (our code: `RED_ONCE(15)` → returns dummy view reading 0) |
| Shader declares 2D, texture has >1 layers (2DArray) | Accepts | Rejects (forces 1 layer) |

**Log evidence:**
```
[RED] shader declares a cube, texture ID 5806 has 1 layers (cube-compatible 0): reads 0
```

### 5. Dummy View → Reads 0 → Frozen Sway + Flicker
- `tex_view_for_` returns `VK_NULL_HANDLE` → `dummy_view()` → all zeros
- Vertex shader samples wind map → gets `(0,0,0,0)` → **zero wind offset = frozen sway**
- Partial texture updates between frames → **flicker**

## Why Eden + PanVK Works
Eden has its own Maxwell→Vulkan translator that gets texture dimensions correct from PC reflection. Paldea-Native uses Ryujinx translator with missing facts → defaults to 2D.

## Why Arceus Works on Same Engine
| | Arceus | Z-A |
|---|---|---|
| **Sway mechanism** | Transform Feedback (TF capture) | **Vertex Texture Fetch** |
| **TF path** | `ha_grass.bnsh` → TF → PanVK has `vertexPipelineStoresAndAtomics` ✓ | Not used for vegetation |
| **Vertex fetch** | Not used for grass | `materialtransparent` VS → `ImageSampleExplicitLod` |

Arceus avoids the bug entirely because its sway uses TF (which PanVK supports), not vertex texture fetch.

## Current Patch Attempts (Incomplete)

### Commit 3c0625d: Cube Fallback
```c
// Changed hard fail to fallback for cube mismatch
if (k == 2 || k == 3) { if (!x->cube_ok || ns < 6) { ... fallback to 2D } }
```
**Didn't work** because vegetation VS declares 2D, not Cube.

### Commit 8f3861e: Comprehensive 2D Fallback
```c
// Added fallback for 2D shader + multi-layer texture
if (k == 0 && x->layers >= 6 && x->cube_ok) { k = 2; vt = VK_IMAGE_VIEW_TYPE_CUBE; ns = 6; }
else if (k == 0 && x->layers > 1) { k = 1; vt = VK_IMAGE_VIEW_TYPE_2D_ARRAY; }
```
**Didn't work** - likely because:
1. The wind map texture doesn't have `cube_ok=1` (not created with `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`)
2. Or the layer count check fails (`x->layers` may be 1 if registered as single-layer)

## The Real Fix Needed

### Option A: Fix Translator Default (Correct Approach)
In `dmsh_xlate/Program.cs`, don't default to 2D. Use heuristic or query actual texture:
```csharp
// Current (line 59):
if (t == null) { Notes.Add($"texture handle {handle:X} ... using 2D"); return SamplerType.Texture2D; }

// Should be: defer to runtime, or use Cubemap heuristic for environment/lighting textures
```

### Option B: Runtime View Creation Must Match Texture Reality
In `tex_view_for_`, the view must be created with the **texture's actual layout**, not the shader's declaration:
```c
// When shader says 2D but texture has 6 layers, we need to know if it's:
// - Cube map (6 faces) → VK_IMAGE_VIEW_TYPE_CUBE
// - 2D Array → VK_IMAGE_VIEW_TYPE_2D_ARRAY
// Current code only checks cube_ok flag
```

### Option C: Force Correct Dimension via Game Profile
Add `tex_unwritten_one` or similar to Z-A's `shader_facts_manual.tsv` for the wind map texture IDs (need to identify which texture IDs the vegetation VS binds).

## Immediate Debugging Steps

1. **Identify the wind map texture ID(s)** bound by the vegetation VS:
   - At draw time for `65ea8aa65627be6e` / `4ee90228d8302959`
   - Check `S.tex[0][slot]` for the 3 sampled image bindings

2. **Check that texture's registration**:
   - `x->layers`, `x->cube_ok`, `x->is3d`
   - How it was created (packaged vs runtime)

3. **Compare Arm driver vs PanVK behavior** for that specific texture

## Files to Investigate
- `dm/gfx/nvn/nvn_vk.c` - `tex_view_for_()` (lines ~3568-3580)
- `dm/gfx/chains/pre-fmz-drawp/gfx/tools/dmsh_xlate/Program.cs` - `QuerySamplerType()` (line 55)
- `dm/games/0100F43008C44000/shader_facts_manual.tsv` - add wind map facts
- `dm/gfx/nvn/nvn_spv.c` - `spv_reflect()` extracts `dim` from `OpTypeImage`

## Key Code Locations

```c
// nvn_vk.c:3462 - vkind() maps SPIR-V dim to view kind
static int vkind(const spv_res *r) {
    if (r->ms) return 5;
    switch (r->dim) { case SPV_DIM_3D: return 4; case SPV_DIM_CUBE: return r->arrayed ? 3 : 2; default: return r->arrayed ? 1 : 0; }
}

// nvn_vk.c:3568 - texture view creation
int k = vkind(r); VkImageViewType vt = VK_OF_KIND[k];
// ... mismatch checks that return VK_NULL_HANDLE (dummy view)

// nvn_spv.c:68-78 - SPIR-V reflection extracts dim from OpTypeImage
r->dim = (uint8_t)im->b;  // im->b = dim from OpTypeImage
```

## What Works (System Driver)
Arm's proprietary Vulkan implementation is **more permissive** in `vkCreateImageView` - it accepts a 2D view of a 6-layer cube-compatible texture and samples correctly. PanVK's validation (or our pre-check) rejects it.

## Next Session Focus
1. **Find the exact wind map texture ID** used by vegetation VS
2. **Check its `vtex` properties** (`layers`, `cube_ok`, `is3d`)
3. **Determine if `cube_ok` can be set** for that texture (may need `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT` at creation)
4. **Either fix translator default** or **make view creation always use texture's actual layout**
# VIctoryART

A fork of [VIctory](https://github.com/Marvisak/VIctory), a compatibility layer
that runs an Xbox Series title natively on Windows from files the user
supplies. VIctoryART is tuned for **a 16 GB PC with an AMD RX 9070 XT**. It
gathers the best work of the VIctory forks in one place, each one credited
below.

**This repository contains no game files, code or assets.** You need your own
copy of the game. It is not affiliated with or endorsed by the game's developer
or publisher.

## The goal

**A stable 30 fps with ray tracing on and no loss of picture quality**, on a PC
with 16 GB of RAM. The default mode, in the launcher and in every test, is:
Xbox Series X profile, ray tracing on, AMD FSR 4 in performance mode, no frame
generation, output at the screen's size (1080p here).

## Where it stands (10 December 2026)

Measured on one PC: Windows 11, Intel CPU, AMD RX 9070 XT (16 GB), 16 GB of
RAM, in the open world, default mode, 1080p. Each change is compared in ABBA
pairs. Until 4 December midday the test walked (out of the car, forward, short
camera turns). Since 4 December evening it is harder: the character gets out of
the car and the camera turns without stop for 20 s, which keeps streaming new
parts of the world; the frame time is measured over those 20 s.

| | fps |
|---|---|
| Start of 30 November (ray tracing on) | 10-15 |
| 1 December, default mode | about 19-20 |
| Start of 3 December, walking | about 22 (46 ms a frame) |
| 4 December midday, walking | about 27 (median 36-38 ms a frame) |
| 4 December afternoon, walking | about 29 (median 33.3-36 ms a frame) |
| 4 December evening, camera turning 20 s | about 28 (series means 35-36.5 ms a frame) |
| 7 December, camera turning 20 s | about 28-29 (runs 32.9-35.1 ms a frame) |
| Now (10 December), camera turning 20 s | **about 29-30** (run medians 33.0-35.8 ms a frame, one run in three slower) |

30 fps stable (33.3 ms a frame) is nearly reached on the camera test: most runs
have a median of 33.1-33.3 ms, but about one run in three still sits at 34-37 ms. A 10-minute run of
camera turning shows no frame time growing with time. The title caps itself at 30 fps, so 33.3 ms is also the floor until that
cap is lifted.

What sets the frame rate now is our thread that prepares the card's work. It
works about 28-31 ms a frame. The rest is standing: on the threads that
translate the title's list calls, on memory values the title waits for and on
the write-watch query begun ahead (about 2.7 ms). Slow runs came from
stretches where the translating threads stood at a lock while the title
remapped memory for the world it streams; that wait is now gone and frames over
50 ms are about halved. The card is busy about 30 ms a frame, of which the
title's own work is about 22 ms.

What is known to be wrong:

- **Stretched characters** (vertices thrown out for a frame) in some places.
  This happens with one frame in flight too. Card steps, frames in flight and
  the 30 November settings have been ruled out; it is being investigated.
- The loading flyover over the city is very slow on the card.
- The first run after an update compiles pipelines for 1-2 minutes
  (`victory warm --used`, run by the launcher).

## What this fork has done

All of it is behind switches (`VICTORY_*` environment variables); the defaults
are in `Play-VIctory.cmd`.

- **16 GB of RAM**: memory pools, windows and residency sized for 16 GB.
  Pipeline compiles retry with fewer processes when the driver runs out of
  memory.
- **The launcher** (`VIctory-Launcher.exe`, native Win32, in English). It sets
  the console profile, ray tracing, frame generation, the FSR 4 level (ultra
  performance to native), FSR sharpness, the resolution (follows the screen, or
  forced up to 4K), keyboard and mouse, and the game folder.
- **Output at the screen's size**, with the title's 4K interface patched so it
  is not zoomed in at 1080p.
- **AMD FSR 4** through AMD's signed PC DLL, at every quality level.
- **Ray tracing on AMD**: the ray-tracing defaults from the Whiplash project,
  with pipelines made ahead by the launcher.
- **Speed (30 November)**:
  - Indirect draws are clamped in one pass per run instead of thousands
    (`VICTORY_CLAMP_RUN`). The card's work went from 53 to 30 ms a frame.
  - Shader translation does less work on the card (`VICTORY_MOVREL_WINDOW`,
    `VICTORY_QUAD_GUARD_UNIFORM`, `VICTORY_RCP_ARCP`). The title's card time
    went from 26.6 to 23.1 ms.
  - More of the submitting thread's work is handed to other threads.
  - New measuring tools: a GPU profiler per pass (`VICTORY_GPU_PROFILE=N`) and a
    clock per stage of the submitting thread.
- **Speed (4 December)**, walking from about 37 to 34-35 ms a frame:
  - Shaders' writes into memory the title never reads back stay on the card
    (`VICTORY_RECOMP_READBACK`, `VICTORY_RECOMP_LAND`; the title's allocator is
    patched at load after a hash check, no mod or DLL is loaded).
  - Read-back targets are made beside a remap of title memory instead of
    waiting at its lock (`VICTORY_TEXBACK_MAKE_NO_WAIT`).
  - The ends of refresh calls are shared: idle threads and the submitting thread
    take claimed ranges and parts of big copies (`VICTORY_REFRESH_STEAL`; the
    submitting thread's wait there went from 5.4 to 0.9 ms).
  - Work that depends only on the lists is done while the submitting thread
    waits for the write-watch query (`VICTORY_ASK_SHADE`, with a check mode).
  - Blocks the title fills whole open whole at their first fault
    (`VICTORY_GUARD_WHOLE_FIRST`), fewer heap calls on the submitting thread
    (`VICTORY_LINE_REUSE`), memory-value waits polled (`VICTORY_VALUE_WAITS`),
    table entries remembered per list (`VICTORY_TABLES_MEMO`), indirect batches
    kept open longer (`VICTORY_INDIRECT_BATCH=4`).
  - Off, for testing: texture queue in shards (`VICTORY_TEXTURE_SHARDS`), windows
    made beside the shadow lock (`VICTORY_LOOSE_MADE_ASIDE`), and the measuring
    lines for lock waits, joins and the title's threads.
- **Speed (4 December evening)**, on the camera test from about 38.7 to 35.6 ms:
  - Windows of title memory are made beside the shadow table's lock
    (`VICTORY_LOOSE_MADE_ASIDE`), the texture queue is split in 16 shards
    (`VICTORY_TEXTURE_SHARDS`) and title allocations over 256 MiB are cut into
    64 MiB sections (`VICTORY_SECTION_BIG`).
  - The title's stores that change nothing test first and its busiest `insertq`
    instructions are replaced, by hash-checked byte patches at load
    (`VICTORY_QUIET_FLAGS`, `VICTORY_QUIET_STORES`, `VICTORY_PATCH_INSERTQ`): its
    guard faults went from about 410 to 142 a frame.
  - The title's stores are put in beside the guard and such blocks are told in
    their 4 KiB parts (`VICTORY_STORE_BESIDE`, `VICTORY_BESIDE_PARTS`).
  - Card time: aliased R32 views read as shared-exponent colour are copied
    texture to texture (`VICTORY_ALIAS_DIRECT`), and the shadow tiles' RT cost
    program's loops are limited (`VICTORY_SHADER_LOOP_LIMIT_OF`).
  - Fixes: descriptor records across a watch page are mirrored whole
    (`VICTORY_RECORD_PARTS`, on), and an upload ahead that lands late no longer
    marks a list's newer refresh clean.
  - Off, for testing: `VICTORY_CARD_TAKE_ASYNC`, `VICTORY_COVERED_REFRESH`, new
    `VICTORY_SHADER_OPT` bits (16384, 32768, 65536, 131072: no gain on RDNA 4).
- **7 December**, ports from the forks' latest work:
  - Root views are refreshed for the size the title's two root view setters
    give (`VICTORY_ROOT_EXACT`, on): about 140 MB a frame asked instead of
    about 5 GB; 4 of 7 pairs won, 1 even, median 36.7 -> 35.2 ms.
  - Stability: a second view heap's table of strides is kept until its list
    has run (the GPU could read it freed), and the title's range allocator
    holds its lock across its slot check (`VICTORY_RANGE_ALLOCATOR_FIX`, on;
    a long-session hang).
  - Off, for testing: numbered copies of released title buffers given back
    (`VICTORY_MEMORY_ORPHANS`), what the title is told of its memory
    (`VICTORY_TITLE_MEMORY`), pipeline workers by RAM and a commit brake,
    shared memory pressure trims (`VICTORY_SEGMENT_TIGHT`), residency
    priorities, empty lists left out (`VICTORY_SKIP_EMPTY_LISTS`), sweeps
    beside young flights and their releases aside, mesh output counts as
    requested (`VICTORY_MESH_COUNTS`), an RX 9000 mesh program left out.
  - A per-minute line counts the view table's growth and the numbered copies.
- **Picture fixes**: hair, eyes, faces, foliage, water, lighting indoors,
  night lights, black cars, noisy edges, plus the forks' fixes.

Inherited from the forks before it:

- **List calls are written down, not carried out, on the title's threads**
  (`VICTORY_THIN`); threads of ours translate them.
- **Submissions are prepared by a thread of ours and joined**
  (`VICTORY_ASYNC_SUBMIT`, `VICTORY_JOIN_PARTS`). Refreshes, compares,
  descriptor records and landings are spread over threads.
- **What shaders wrote comes back beside the write guards**, on a thread of its
  own (`VICTORY_RELAY`, `VICTORY_LAND`).
- **Buffer fills that need bytes still on the card are done on the card**
  (`VICTORY_CARD_STEPS`).
- **The title's renderer is patched to behave like a PC renderer**
  (`VICTORY_PORT_*`): its constants heap is read in place, its descriptor
  stores report what they write.
- **Textures go up on a copy queue of their own**, and textures that shaders
  write go back to title memory (boats float).

Each change's commit message says what it does, where it comes from and what
was measured.

## How to run it

You need:

- Windows 10/11 x64 and a CPU with AVX2;
- a Direct3D 12 GPU with shader model 6.6 and mesh shaders;
- Rust (the toolchain is pinned) and the MSVC build tools;
- **your own copy of the game**: the folder that holds `game_scarlett_master.exe`.

```powershell
git clone https://github.com/Arthiyart/VIctoryART
cd VIctoryART
cargo build --release -p victory -p victory-launcher
copy target\release\VIctory-Launcher.exe .
```

For FSR 4, put AMD's signed `amd_fidelityfx_upscaler_dx12.dll` in a
`fidelityfx` folder next to `Play-VIctory.cmd`. It is in
`Kits/FidelityFX/signedbin` of the
[AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/tree/v2.4.0/Kits/FidelityFX/signedbin).

Then double-click `VIctory.cmd`, choose your game folder once, and press
**Play**. Your choices are kept in `%LOCALAPPDATA%\VIctory\launcher.json`.

## Credits

VIctoryART stands on the work of many people. The history is kept, and every
port names its fork, commit and author in the source. Projects marked *ideas*
gave ideas only, re-implemented here.

**The base**

- [Marvisak/VIctory](https://github.com/Marvisak/VIctory), by Marvis and its
  contributors: the loader, the runtime services, the Direct3D 12 back end and
  the shader recompiler.
- [avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX) (VIctory on an
  RX 7900 XTX): the fork this one started from, and its renderer patches.
- [fxceless/victory-fork](https://github.com/fxceless/victory-fork): the fork
  avatarmanz started from, and the people whose pull requests it carries.
- [Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD):
  the ambient light idea, pipeline workers, and work by romainhedouin.
- [FQY55kai/ZJOU-VICTORY](https://github.com/FQY55kai/ZJOU-VICTORY).
- [myokex/victory-amd](https://github.com/myokex/victory-amd): the guard over
  every view of a page (with Spexivus, joroyt and tightfall), and Joshua Odom's
  reads into title memory.
- Geckomacabre and cxy0072019-sketch: the texture read-back.

**Forks we took code from** (most first)

| Person / project | What |
|---|---|
| [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) (also trustno1/VIctory, trustno1/VIctory-NVIDIA) | Many renderer, memory and submit-path changes; card steps learning (from AvatarManz #434); textures waited for on the card (`VICTORY_WAIT_RESIDENT`, 275044b021), presents paced (`VICTORY_PRESENT_PACE`, 2bb803f758), mapped sections kept (`VICTORY_SECTION_KEEP`, 46a3f4be4e), merged guards (`VICTORY_GUARD_MERGE`, 80c05dd8ab, off) |
| [ProjectLeonida/mandy](https://github.com/ProjectLeonida/mandy) | Renderer and shader fixes, motion blur choice, indirect batches kept open past declared stores and heap reads (`VICTORY_INDIRECT_BATCH=4`, `VICTORY_BATCH_HEAP_READS`: bfd6e580f, 6b4a4fe612, de4e4dc6d, 3bf15b5e0), only changed 4 KiB blocks sent up (TAKE_BLOCKS, 6d0ba44f03, d920d850d0), write-combined parts of split placeholders registered (f85d1790a7); from its perf/holes-kept branch, holes found again held (`VICTORY_HOLES_KEPT`, 742aed0f8, de951a03c, 3e809d4b2, e857efdff by enlight3d; off: few questions here) |
| [ReTerryDavis/ReVIctory](https://github.com/ReTerryDavis/ReVIctory), [zeex64/ReVIctory](https://github.com/zeex64/ReVIctory) | Renderer, memory and runtime work; never-read-back memory left on the card (`VICTORY_RECOMP_READBACK`, `VICTORY_RECOMP_LAND`: ReTerryDavis/ReVIctory ee24708fee, e69bd17), quick fault path (`VICTORY_FAULT_QUICK`, 1ee967b8af by zeex64), big allocations cut into sections (`VICTORY_SECTION_BIG`, 054bf1e925 by FeelsGoodMan2, PR #3; also Androtim/MiniVI 7fa2a818bc), raw view regions for shader read reuse (40b5f9ccf7 by zeex64), shared memory pressure trims (`VICTORY_SEGMENT_TIGHT`, 6096c210ba by SovietBearz0r, from crossducking/RAZDA4A-XEN), the title's range allocator fix (`VICTORY_RANGE_ALLOCATOR_FIX`, fdeff95583 by SovietBearz0r, after lobomfz/VIctory-xmem PR #466 a8df01cd62 by vMohammad24), pipeline workers by RAM (`VICTORY_PIPELINE_WORKERS_BY_RAM`, e73ffbed44), sweeps beside young flights (`VICTORY_SWEEP_IN_AIR`, ed23e95e85 by Jonas G. Morsch), the title's endless instance lookup stopped (`VICTORY_TINT_LOOP_FIX`, 40a5111 by SovietBearz0r: the freeze after the house repairs), heap reads by their first lane (`VICTORY_HEAP_FIRST_LANE`, 087d7d9 by SovietBearz0r), samplers in view heaps made null views (`VICTORY_SAMPLER_IN_VIEWS`, c8e29fa7 by staticman256; also SandBar-developer/VIctory-SandBar af455ee6d6, Paliton/Darner e692eee4 by Leccks), pool blocks dropped after the lock (b172f03 by SovietBearz0r), the title's weather patches (`VICTORY_WEATHER_FIX`, 5aed864 by zeex64; off), the page directory refreshed by parts (`VICTORY_DIR_CHUNKS`, 45be1dd by Zalthor, PR #290; off: lost here); round 22: a wave32 program's lane number kept in the console wave (`VICTORY_MBCNT_WAVE32`, 2fa8ca4 by SovietBearz0r, from larp PR #2257 by popgirl993, 92a4c6b), card waits bounded with the device's removal reason (`VICTORY_CARD_WAIT_BOUND`, 42af25e by SovietBearz0r, after larp #3372) |
| [voidopcode/vilocity](https://github.com/voidopcode/vilocity) | Stretch remedies, mesh shader fixes; root views at the title's size (`VICTORY_ROOT_EXACT`, 6d23dc0fff, eb0ccf088e, native/ only); what the title is told of its memory held under its limit (`VICTORY_TITLE_MEMORY=cap`, 38f33ead87); the title's pool of one-pass resources left to the card (`VICTORY_ALIAS_POOL`, 26eee6279c); streamed chunks final from placement to release (`VICTORY_FINALS`, c850f3510f, with the same idea in hybrid2391/jaxe by MrEikka; off); native/ only; slots of released textures made null (`VICTORY_RELEASED_SLOTS`, f5a62e855, engine part only, with hybrid2391/jaxe f5227c30b by MrEikka and the fence gate of ReTerryDavis/ReVIctory 4b86299 by zeex64; off); card copies of buffers as pieces of our own blocks (`VICTORY_CARD_PIECES`, abfc5f3, e9769b2, engine part only; off) |
| [gamingwithhomie/larp](https://github.com/gamingwithhomie/larp) | Stride tables of rebound view heaps kept (a3eef6663d by yyc160); the title's own memory told (`VICTORY_TITLE_MEMORY=title`, de9b9cd86e by smacket, PR #1491); numbered copies given back (`VICTORY_MEMORY_ORPHANS`, 4778214, rewritten); residency priorities (`VICTORY_RESIDENCY_TIERS`, 6308c71d9b by eyyun, with fxceless/blackbebec 7a3a9b4553); pipeline workers by RAM (e168b47bd0); the placed view padding cause (a3e55315a7, d569e1002d by unluckiestly) named beside our earlier fix; the boat-mission case of the title's endless instance lookup (cf2ef8f by Molier, after #553); typed null UAVs under float handles (`VICTORY_NULL_UAV_CLASS`, 177e776 by Sanjeev Kumar); fence waits without an event that block (1a28577 by Mert Bak, #2201/#2215); loop exits and join edges (`VICTORY_LOOP_EXIT`, `VICTORY_JOIN_EDGES`, `VICTORY_BOUNDED_LOOPS`, ca64b8f by ambrosia-works, from codec-d/cool_fox 6becc5fc2, 1e316adbe, with BosequiousBohai/Native-Runtime-AMD e23dbdf, bfc7303; off); tile mappings after earlier copies (0cf2a35 by vanya890), unchanged fixed-function state left out (`VICTORY_STATE_DEDUP`, 54bf91a by Logan, #1557; off), barriers with SYNC_NONE counted (`VICTORY_BARRIER_STRICT_NONE`, 365b248 by vanya890, #2389); round 22 (larpcity/larp): DirectStorage real-time reads as their own class (`VICTORY_DSTORAGE_REALTIME`, f9d8aee by vanya890, #4014), the rectangles bound check widened (fab4a9d by amazedturnip), the title's fence wait parked (`VICTORY_TITLE_FENCE_WAIT`, 25234f6 by ExzoTikStyle, #4477; same idea in niansi12580/kestrel-next fddffe6; off), the crash handler hardened (dee0d4f, #2213) |
| [iceboerg00/larp-amd](https://github.com/iceboerg00/larp-amd), [tyr0nsur/Darner](https://github.com/tyr0nsur/Darner) | Mesh output counts as requested (`VICTORY_MESH_COUNTS`, Darner b7e8f43e2b by kisekinopureya, via larp-amd 91a0ffeaec); an RX 9000 mesh program left out (`VICTORY_AMD_LEAVE_OUT`, a8ec6b5a46); larp-amd: tile mappings of reserved buffers after our copies (`VICTORY_TILES_AFTER_COPIES`, be97eb58), the compiler guard widened to the driver's compiler (`VICTORY_COMPILER_GUARD=wide`, fdfe2bd8 by Gabriel, PR 584; off) |
| [VGLALALA/ReVictory-RDNA3](https://github.com/VGLALALA/ReVictory-RDNA3) | Empty host lists left out (`VICTORY_SKIP_EMPTY_LISTS`, f4643bdcb1); pipeline commit brake (`VICTORY_PIPELINE_COMMIT_BRAKE`, c7325fa0f5 by Sting Zhang, PR #105) |
| [edsuuu/VI-BR-PORT](https://github.com/edsuuu/VI-BR-PORT), [edsuuu/VIctory](https://github.com/edsuuu/VIctory) | Picture fixes; copies split under their parts (`VICTORY_UNDER_PARTS`, 93912c270, after Kemerd/VIctory-NVIDIA-RT e994b9005, cdef33923; off: slower here), card step buffers kept (445cad13a), and exact submit-path savings (3d0e6b400, 4e26b2dff, 84b6034aa, 89d663eb4) |
| [johncitizen/VIctory-NVIDIA](https://github.com/johncitizen/VIctory-NVIDIA) | Draws no longer wait for a pipeline sent to the driver's compiler (`VICTORY_PIPELINE_SKIP_COMPILES`, `VICTORY_PIPELINE_COMPILE_GRACE_MS`, `VICTORY_PIPELINE_WAIT_EACH_MS`: c7f3c36e6b, b316544ed0); from b316544ed0, off: refresh checks without locks (`VICTORY_REFRESH_LOCKFREE`, after trustno1-coder/VIctory-NVIDIA 27d312d38d, PR #1094), the submitting thread alone on a core (`VICTORY_ISOLATE_SUBMIT`, `VICTORY_SIBLING`), thread priorities by role (`VICTORY_PRIORITY_TIERS`, `VICTORY_VIEWS_HELPER`, `VICTORY_LIST_BELOW`, after upstream PR #1857), the guard lock kept (`VICTORY_KEEP_GUARD_LOCK`) |
| [SandBar-developer/VIctory-SandBar](https://github.com/SandBar-developer/VIctory-SandBar) | Arena uploaded on write (`VICTORY_ARENA_UPLOAD`, `VICTORY_ARENA_UPLOAD_CHECK`: ba56603ec8, off), changed runs found with SIMD (`VICTORY_CHANGED_RUNS_SIMD`, 19eb334826), sweep releases on a thread of their own (`VICTORY_SWEEP_RELEASE_ASIDE`, f4760bab5b) |
| [codefloe.com/TrustNo1/Darner](https://codefloe.com/TrustNo1/Darner) | The constants heap kept as a twin on the card (`VICTORY_HEAP_TWIN`, ea36ba9 by trustno1-coder, with ef01f05 and 595c42e by Ondra97, the AMD loss guard 1cc3562 and cb9418a; off), list views per frame (15fe2f9 by hingeowl), constant rows out of loops and the shadow tiles' loop limit (89889c2a4e, PR #76 by cafe), an upload ahead that lands late keeps a list's newer refresh (cc3a00d150 by tyr0nsur, PR #104; also mandy d7ffd88c37 by OreoFR), descriptor records across a watch page (7a2c516b24, after readmet3xt-lab/foxhound PR 504; also mandy 14e1966f65, e0079b1527 by MoonEyes, and MiniVI ab8e3372b8); from its rebar branch by Lucid: the shadow tile loop bounded (`VICTORY_TILE_BALANCE_CLAMP`, 4aa5ce6), the indirect clamp's whole-group shortcut (`VICTORY_CLAMP_FITS`, bc1fc80, 44ea0cb, after larpcity 81f6c0e; off), DirectStorage zlib chunks by libdeflate (`VICTORY_INFLATE`, d3b9676, a2f351d; libdeflater, Apache-2.0, and libdeflate, MIT), small reads past one too big for staging (`VICTORY_DS_SMALL_FIRST`, 9ddf5ee, after larp a9a94f5; off), streamed buffers as pieces (`VICTORY_PIECES`, 99d6074, c03b879, fe03066, after CNF-Larp by recklessfish; off: lost here); the title's lists recorded on more threads (`VICTORY_RECORD_THREADS`, 3fa26046ab by trustno1-coder, after CNF 1c2a608 by recklessfish; off, uses iced-x86, MIT); nothing from its `console_insn*` files (GPL-2.0-only); round 22: biased raw twin offsets clamped (`VICTORY_TWIN_BIAS_CLAMP`, c559a49; off), denormal floats flushed on the title's threads (`VICTORY_DENORMALS`, 5af6989, from GIMZZY's larp v3.0.0 as fitted by DropItLikeItsHot; off); the crash handler hardened (Lucid 1dd4e0c, MasterWolf 58dc153) |
| Knight-HD/Tamiami | Spare card memory grown by the longest need (`VICTORY_SPARE_CARD_GROW`, e22a5ea7a); the title's stores that change nothing tested first and its busiest insertq replaced (`VICTORY_QUIET_FLAGS`, `VICTORY_QUIET_STORES`, `VICTORY_PATCH_INSERTQ`, 434ac25974 by arthur) |
| lobomfz/VIctory-xmem | Guards over shared chunks (`VICTORY_GUARD_SHARED_CHUNKS`, ba02ef79ac by delacor); dominated raw view reads reused and directory looks marked pure (`VICTORY_SHADER_OPT` 65536 and 131072, fd19a20614 by lucalocastro, 36df108 by Erik, PR #166; off); pages shown in more than 64 views no longer left clean (009e892 by Luxuride), committed memory counted without reading card pages (76eddb856d by Mateo Zariquiey), sweep steps spread out (`VICTORY_SWEEP_STAGGER`, 13c3b8e870, c1a9cefc06 by Oliwier Kulczycki; off), guards set 32 blocks at a time (`VICTORY_GUARD_CHUNKS`, f768c44 by Not4Eric; off), nothing buried before the bury lag at the start (6be2d90 by delacor, PR #775), texture slots at a reused address checked (`VICTORY_VA_REUSE`, 443cac0 by Tim-van-Oudheusden; off), shadow tile lists read as integers (`VICTORY_SHADOW_TILE_INT`, 90e0ffd, d5b11d8, 77f18c8, 51da983 by delacor, PR #669, after larp #730; off); round 22 (Tim-van-Oudheusden): slot marks taken 8 at a time (`VICTORY_TAKE_WORDS`, 7369f46, take part; off), barriers keep what they name and card heaps retired (`VICTORY_BARRIER_KEEP`, e081e62; off in Play-VIctory.cmd), exact normalized decode by product and class tests as ranges (`VICTORY_NORM_FMA`, a50ebfb; off) |
| Androtim/MiniVI | Sharded shadow table and placed views seen (`VICTORY_SHADOW_SHARDED`, `VICTORY_PLACED_SEEN`, 5bfc066cdd, PR #331 by PiloteCode; off: lost here) |
| Kiloutre/kilo-nvidia | Stores put in beside the guard told in their 4 KiB parts (`VICTORY_BESIDE_PARTS`, eb90b2bec4; `VICTORY_STORE_BESIDE` on, 9943cc7174), refresh steps covered by an earlier range left out (`VICTORY_COVERED_REFRESH`, 75bce11390, 47c7b8f45b; off), card copies taken beside the submitting thread (`VICTORY_CARD_TAKE_ASYNC`, after bdba3fbec1, 509f3bbea1, 02c2436af5, 78064643bb, c1ab1dec7d; off); all by Kiloutre |
| Lesloo/longroad | Aliased views copied texture to texture (`VICTORY_ALIAS_DIRECT`, bd4446256a, d086e66a04, after mandy 42ff296c by NotRexed); the address hash 8 bytes a round (afc97b95ab) |
| ggwp/Darner, Vect/veccnf | AMD translator fixes: size and handle loads kept apart (`VICTORY_SIZE_HANDLE_APART`, 99cf2274 by ggwp, a port of DexNom/VIctory PR 62; also veccnf 431ee29b29), first-lane heap reads for pixel programs only (f2fca56f, after iceboerg00/larp-amd), 64-bit multiply-add in dwords (03e1d3b by liam) |
| hingeowl/Darner, BeornBlackclaw/Darner | Idle view-heap slots let go (`VICTORY_UNPIN_IDLE`, cde5681a by hingeowl, from ReTerryDavis/ReVIctory 5c47b6d8bc by zeex64; off); failed covers tried once a frame and kernel reads opened late (`VICTORY_GUARD_COVER_ONCE`, `VICTORY_KERNEL_OPEN_LATE`, 1fe43f00, 2e05bc4a by Xebeth; off) |
| Nesyth/ReVIctory-RT | Sleep(0) polls parked (`VICTORY_SPIN_PARK`, 168dd7a18e, after larpcity/larp #1657; off); the same denormal idea as `VICTORY_DENORMALS` (f8d7cddb82) |
| OceanDrive | Static root signatures (`VICTORY_ROOT_STATIC`, 4a03cec by SpaYco; off); 8 threads for copies split under their parts (`VICTORY_UNDER_THREADS=8`, idea of fe4ccc5); shader-read textures typeless in their sRGB family (`VICTORY_SRGB_TYPELESS`, cb5ad3477 by SpaYco; off) |
| redoskance/victory-linux-gentoo | Compute in waves of 32 on a 64-lane host (`VICTORY_CS_PREFER32`, 3e59e60; off: lost here), copies at their place with scoped barriers (`VICTORY_PLACE_NARROW`, 3e59e60; off: lost here) |
| Jhonatanx1/RDNA1-RX5700XT, DanShag/deVIant, CNF Larp | From CNF Larp build 67a25de (authors not named in the published source), through DanShag/deVIant 45b3d55, 43b7e9c and Jhonatanx1 6785ea5: unchanged view table dwords left out (`VICTORY_VIEW_MIRROR`; off), held submissions looked at without blocking (`VICTORY_RELEASE_HELD_SOFT`; off), heap tables remembered per list (`VICTORY_HEAP_TABLES_CACHE`; off), draw states reused (`VICTORY_LIST_REUSE`; off) |
| VictoryX-dev/VictoryX | Native bit field extracts (`VICTORY_NATIVE_BFE`, 48b8b2d, #73, with Szabolcs05; off) |
| Layne/larp | Point samples rounded as the console does (`VICTORY_POINT_ROUND`, 9ffcb88, f5517fb by aptenstudio; off) |
| BosequiousBohai/Native-Runtime-AMD (round 22) | Barrier calls counted, per-thread scratch and one texture-state lock per call (`VICTORY_BARRIER_FAST`, 121d8d4; off) |
| vi-rdna4/VIctory-9070XT | Placed fills on the card (`VICTORY_PLACED_FILL_CARD`, 7b47335; off) |
| [readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound) | Renderer fixes; root views read up to the next texture in use (`VICTORY_STREAM_BOUND`: 0aab0c58fc, 9210cdf2f8, ee4c7142dd, after SandBar-developer/VIctory-SandBar e4142045); builder calls skipped with ray tracing off (`VICTORY_BVH_STUB`, 467bbf63ab, PR #418 by wellisrite); the read-only skip's guard (`VICTORY_GPU_RO_GUARD`: 20ee694171, 1cbf91b05e, 146119b173, 0ad96e4956, d060d17dbc); hot guarded blocks opened whole (`VICTORY_GUARD_FINE_HOT_MS`, 23a60571b3); dynamic slot lock waits (dd2f75f955); shadow rays from the hardware query (`VICTORY_HW_RT_LIFT`, 9280e07e2b, f7c1eb4404, off: slower here) |
| [monte-alt/vesper](https://github.com/monte-alt/vesper) | Flights' writes looked at by the sub-ranges refreshed (`VICTORY_STALE_SPANS`, 606b788bb5) |
| [ByBogdy/victory-bogdy](https://github.com/ByBogdy/victory-bogdy) | From c911af088e, 34399c776c, c4dbea2857, 4e1be9a884, keeping their sources: the guard lock spun before sleeping (`VICTORY_GUARD_SPIN`, trustno1-coder/VIctory-NVIDIA PR #3523), the present's list without the heaps' records (`VICTORY_PRESENT_ALONE`, ReTerryDavis/ReVIctory 57aa7d105f), one asking for a refresh's gaps (`VICTORY_GAPS_ONE_ASK`, trustno1-coder/VIctory-NVIDIA dc66b9b787, PR #2656), quiet textures hashed less often (`VICTORY_TEXTURE_TURN_MAX`, foxhound PR #83), the title's flush list in the call around it (`VICTORY_TITLE_SUBMIT_MERGE`, ReTerryDavis/ReVIctory 59143e23, caaa1354), inverted boxes missed, builder coherence where asked and loop limits per program (`VICTORY_BVH_INVERTED_MISS`, `VICTORY_BVH_COHERENT_GLC`, `VICTORY_SHADER_LOOP_LIMIT_OF`: trustno1-coder/VIctory-NVIDIA #3063, #3067), new textures started cold (`VICTORY_TEXTURE_COLD_START`, trustno1-coder/VIctory-NVIDIA PR #4509) |
| [RedLightDOWN/VIvidia](https://github.com/RedLightDOWN/VIvidia) | Blocks of title buffers the card writes kept on the card (`VICTORY_GPU_RESIDENT`, 0c14ae5eff; off) |
| [caiocpl/victory-low-end](https://github.com/caiocpl/victory-low-end) | From 094c272a08, 738b5f9cc3: card copies' lists reset aside (`VICTORY_CARD_BEFORE_ASIDE`), retire once (`VICTORY_RETIRE_ONCE`), list buffer pool (`VICTORY_BUFFER_POOL`), upscaler recorded later (`VICTORY_EXTERNAL_LATER`), title priority cap (`VICTORY_TITLE_PRIORITY_MAX`); opt-in DXIL passes 651fbac97a, 18b2c93c6c, 70981f3347, aaa9fe248d, ade8249c53, 6a52a47b5a (`VICTORY_SHADER_OPT` 4096, 8192, 512, 1024, 2048) |
| [vix0e0e/VIctory-LITE](https://github.com/vix0e0e/VIctory-LITE) | Low-memory modes |
| [eikkapine/victory-amd](https://github.com/eikkapine/victory-amd) | AMD fixes, keyboard and mouse, the startup video skipped (VICTORY_SKIP_INTRO, 803a301c47), stale placed textures let go (`VICTORY_STALE_TEXTURES`, a60ac13880) |
| [ZigZagBoi1/ScarlettPort](https://github.com/ZigZagBoi1/ScarlettPort), [letstalkaboutdune/ScarlettPort](https://github.com/letstalkaboutdune/ScarlettPort), [DexNom/ScarlettPort](https://github.com/DexNom/ScarlettPort) | Fixes from its `engine/` (GPL-3.0-or-later); nothing from its `runtime/xcl/` (GPL-2.0-only) |
| [tshadofr/Leila](https://github.com/tshadofr/Leila) | Ray tracing and HDR fixes |
| [ITzNomadic/VIctory](https://github.com/ITzNomadic/VIctory) | Fixes |
| [DexNom/VIctory](https://github.com/DexNom/VIctory) | Ray tracing fixes, cube gradients, sparse textures, the Series X 4K profile and the PC FidelityFX bridge |
| [TaynanGT/Vice-Tay](https://github.com/TaynanGT/Vice-Tay), [rayane-creato1r/Vice-Tay](https://github.com/rayane-creato1r/Vice-Tay) | Placed view leak fix, copies at their place handed back to COMMON (6ca29bc1b8, Belobug#425 by MamaLeVrai), a page map's stale owner dropped (fddf8c795e by ahmetbagci) and others |
| [cxchhh/victory-gta6](https://github.com/cxchhh/victory-gta6) | Lighting and descriptor fixes, only what reads a title write is flushed first (VICTORY_WRITTEN_AT, 872106959e) |
| [fxceless/VIctory](https://github.com/fxceless/VIctory) | Fixes |
| [fxceless/victory-fork](https://github.com/fxceless/victory-fork) | Ray-tracing node reads kept near their page (`VICTORY_MEMORY_NEAR`, f299fba1a0); only that change, not its tree |
| [kyokyotosh/VIctory-6700XT](https://github.com/kyokyotosh/VIctory-6700XT) | RDNA2 memory limits, prelude pool (kyoto) |
| [Biskwit/VIctory-reloaded](https://github.com/Biskwit/VIctory-reloaded) | Preludes and Present on the sender, the card-steps plan once, one walk per list (75daf09, a82c8c6, 0cbf553, 0217262), refresh stamps (9d4a6d25c1, 7ca8d60133), card copies looked up by address (18d69b1d59); by way of bymsec/victory-rx580 |
| [ImTaneax/VIctory-RTX3050-4gb](https://github.com/ImTaneax/VIctory-RTX3050-4gb) | The landing thread tells the title at its first signal (VICTORY_RELAY_EACH, bd79bb1825) |
| [bymsec/victory-rx580](https://github.com/bymsec/victory-rx580) (Old Wolf) | Shared command allocators, finer shadow windows with tails, idle host list cap (4eb021c, 9061cbc); write-combined title memory left out of landings and card compares (`VICTORY_SKIP_WC_LAND`, `VICTORY_SKIP_WC_COMPARE`: f06c9e4, f2341cb, off: stretches here); by way of it from ITzNomadic/VIctory ce8f46eb: preludes recorded in one batch (`VICTORY_PRELUDE_BATCH`, 5108b97), upload buffers made resident at creation (`VICTORY_UPLOAD_RESIDENT`, 6a174a4), burials on a reaper thread (`VICTORY_BURY_ASYNC`, 33699a5), descriptor tables given back in batches (`VICTORY_BATCH_FREE`, ed4af0b), texture read-backs landed in parallel (`VICTORY_TEXBACK_PARALLEL`, 4ff8206), the relay fetch list's name (9a18944) |
| [crossducking/RAZDA4A-XEN](https://github.com/crossducking/RAZDA4A-XEN), [RAZDA4A/victory](https://github.com/RAZDA4A/victory) | Fixes |
| [Kemerd/VIctory-NVIDIA-RT](https://github.com/Kemerd/VIctory-NVIDIA-RT), [Ahyildiz/nvidiart](https://github.com/Ahyildiz/nvidiart) | Ray tracing |
| [codec-d/cool_fox](https://github.com/codec-d/cool_fox) | Residency, heap sweep, audio refill |
| [zortos293/XSEmu](https://github.com/zortos293/XSEmu) | The refreshes' time split (ed58ff898d, f518cc9be1, 550e6de709, 4027f63cb9, de68b95d72, 88c006ea0b, a87bdabd8f), the copies spread in one dispatch (`VICTORY_COPY_SPREAD`: 84f86a1822, 49722caa4d, 489b46a7e6, fee6cdc12f, 173c30dbb3, 5d4dd86f43, 9277334331, 2d9265c3a3), the card's compares recorded aside (`VICTORY_CARD_ASIDE`: d1a0e46b5b, 07fa69eaf6), shader containers kept in a file and staging bytes let go once uploaded (`VICTORY_SHADER_SPILL`, `VICTORY_STAGING_FREE`: 33b09a8c, 4bd418e6), small card buffers packed (`VICTORY_SMALL_PACK`: 6434db9d, 574de6dd; off); taken from its tree after its move to GPL-3.0-or-later (4507577529) |
| [xcl-dev/xcl](https://github.com/xcl-dev/xcl) (raylitebull, Alp Pesen) | GPU-written textures kept over page mappings (c06cf4191, 0b985d7e0), BVH box grow and inactive rays (f9fd4bfbc), the console-only CPU instruction decoder and emulation (`insn.rs`, `eh.rs`), the write-watch gap knob (3bb095a07d, `VICTORY_ASK_GAP_KB`), committed memory remembered instead of asked of the kernel (idea of 3e04ddb464, `VICTORY_COMMITTED_CACHE`), submissions of lists holding only syncs folded into the next one (`VICTORY_FLUSH_SUBMIT_SKIP`, fb0f23b2, d6175c83, deac669d, 36d8b366, 75b71bfd); all taken from its tree after its move to GPL-3.0-or-later (06f90c198) |
| [skornuta/victory-memory-stack](https://github.com/skornuta/victory-memory-stack) | Memory |
| [cocainebunnylaboratories/cblvictoryvi](https://github.com/cocainebunnylaboratories/cblvictoryvi) | Fixes |
| [rorodev6/victory-nvidia-megafork](https://github.com/rorodev6/victory-nvidia-megafork) | Fixes |
| [Coldtrain/VIctory-RDNA2-Relay2](https://github.com/Coldtrain/VIctory-RDNA2-Relay2) | Relay |
| [AirKyzzZ/VIctory-NVIDIA](https://github.com/AirKyzzZ/VIctory-NVIDIA) | XNetworking callback; with trustno1 PR #3498, changed pieces captured by the card compare (VICTORY_LAND_CAPTURE, remijn 7addcfc7e4, after Belobug a95dc90a) |
| [ReZOnGithub/VIctory-lap](https://github.com/ReZOnGithub/VIctory-lap), [aki-gta6/aki-runtime](https://github.com/aki-gta6/aki-runtime), [Biskwit/VIctory-reloaded](https://github.com/Biskwit/VIctory-reloaded), [BackseatDrivers-Unbound/VIctory-AMD-RT](https://github.com/BackseatDrivers-Unbound/VIctory-AMD-RT), [MystifiedSky/VIctory-NVIDIA-Improved](https://github.com/MystifiedSky/VIctory-NVIDIA-Improved), [maren-halv/VIctory-DXR](https://github.com/maren-halv/VIctory-DXR), [naixue2233/Yuk1-nvdia-gta6](https://github.com/naixue2233/Yuk1-nvdia-gta6), [neverresetbr/ICONIC-GDK-NVIDIA](https://github.com/neverresetbr/ICONIC-GDK-NVIDIA), [Op-lite/OP-lite](https://github.com/Op-lite/OP-lite), [D33T0X/Native-Runtime](https://github.com/D33T0X/Native-Runtime), [felicienradio/cold-project-vi](https://github.com/felicienradio/cold-project-vi), [vitutu1/victory-perf](https://github.com/vitutu1/victory-perf), [JMAN730/victory](https://github.com/JMAN730/victory), [Ajamix/victory-rdna1](https://github.com/Ajamix/victory-rdna1) | Smaller fixes, each credited where it was ported |

**Ideas only**

- The **Whiplash** AMD ray-tracing project: the ray-tracing defaults.
- [fxceless/blackbebecomp](https://github.com/fxceless/blackbebecomp): the
  "zero-copy" memory model and the waits counted by cause.
- [monte-alt/vesper](https://github.com/monte-alt/vesper): in-place hot memory
  (tried, left off); keeping page-mapping destinations out of it (94799de91c,
  `VICTORY_PORT_HOT_ALIASED`); hot pages given their place in a fresh run, the
  fresh-run search and the commit marking of views (2b850a4637, 1c8e01205a,
  `VICTORY_ARRANGE_HOT`).
- californiaAlmonds/OpenScarlett: the timer resolution idea (c074d85).
- [PastiiJay/klbf-lab](https://github.com/PastiiJay/klbf-lab): being ported.
- [XCL](https://github.com/xcl-dev/xcl) (GPL-3.0-or-later since 06f90c198,
  GPL-2.0-only before) was also read for how the same title behaves under
  another layer. Its code here is only what is credited above, from its tree
  after 06f90c198.

Thanks also to everyone who tested and reported on these forks. This fork's
changes were made with [Claude Code](https://claude.com/claude-code).

## Licence

GPL-3.0-or-later, as VIctory. See [LICENSE](LICENSE); the one file that is not
covered is named in [docs/asset-policy.md](docs/asset-policy.md).

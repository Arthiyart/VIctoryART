@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not "%~1"=="" if /i not "%~1"=="pareto-residency" (
  echo Usage: Play-VIctory.cmd pareto-residency 1>&2
  exit /b 2
)
if not defined VICTORY_GAME_DIR set "VICTORY_GAME_DIR=%~dp0..\game"
if not exist "%VICTORY_GAME_DIR%\game_scarlett_master.exe" (
  echo Set VICTORY_GAME_DIR to your own dump folder containing game_scarlett_master.exe. 1>&2
  exit /b 2
)
set "runner=%~dp0victory-3d-rtx-pareto-residency.exe"
if not exist "%runner%" set "runner=%~dp0target\release\victory.exe"
if not exist "%runner%" (
  echo Extract the Windows release or run cargo build --release --locked -p victory. 1>&2
  exit /b 2
)
rem Hosts with 20 GB of RAM or less: Windows caps the PC memory shared with
rem the card at half the RAM (about 7.9 GB on 16 GB), which a world load filled
rem until every allocation failed. Cap the textures the title fills, put
rem windows of title memory in card memory the CPU maps, and cut them finer.
set "VICTORY_HOST_RAM_GB="
for /f %%m in ('powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)" 2^>nul') do set "VICTORY_HOST_RAM_GB=%%m"
if defined VICTORY_HOST_RAM_GB if %VICTORY_HOST_RAM_GB% LEQ 20 (
  if not defined VICTORY_RIPE_BLOCKS set "VICTORY_RIPE_BLOCKS=2"
  if not defined VICTORY_WINDOWS_BAR_MB set "VICTORY_WINDOWS_BAR_MB=4096"
  if not defined VICTORY_WINDOW_KB set "VICTORY_WINDOW_KB=1024"
  if not defined VICTORY_TEXTURE_KEEP set "VICTORY_TEXTURE_KEEP=0"
)
if not defined VICTORY_RESIDENCY set "VICTORY_RESIDENCY=1"
if not defined VICTORY_TITLE_PRIORITIES set "VICTORY_TITLE_PRIORITIES=0"
if not defined VICTORY_AMBIENT_AIR set "VICTORY_AMBIENT_AIR=1.5"
if not defined VICTORY_CACHE_DIR set "VICTORY_CACHE_DIR=%LOCALAPPDATA%\VIctory\cache-pareto"
if not defined VICTORY_TEXTURE_NO_WAIT set "VICTORY_TEXTURE_NO_WAIT=1"
if not defined VICTORY_RELAY set "VICTORY_RELAY=2"
if not defined VICTORY_WIDE_BACK set "VICTORY_WIDE_BACK=1"
if not defined VICTORY_CARD_REHASH_RUNS set "VICTORY_CARD_REHASH_RUNS=1"
if not defined VICTORY_JOIN_COPIES set "VICTORY_JOIN_COPIES=1"
if not defined VICTORY_INDIRECT_WINDOW set "VICTORY_INDIRECT_WINDOW=1"
if not defined VICTORY_RELAY_COPY set "VICTORY_RELAY_COPY=1"
if not defined VICTORY_CARD_STEPS set "VICTORY_CARD_STEPS=2"
rem Card steps send fills before the title is done writing some constant buffers
rem (skinning matrices): stretched characters. LEARN waits for the pages that
rem changed after sending (trustno1 fc0a483653 via AirKyzzZ; user check 30 Nov: clean).
rem Off again (1 Dec): stretches came back with CARD_STEPS=0 too, and learned pages
rem made the frame rate come in waves.
if not defined VICTORY_CARD_STEPS_LEARN set "VICTORY_CARD_STEPS_LEARN=0"
rem Level 4 with heap reads: batches kept open past programs whose stores all go through declared
rem views and past programs that only read views picked from the heap (ProjectLeonida/mandy
rem bfd6e580f, 6b4a4fe612, de4e4dc6d, 3bf15b5e0): 4 Dec ABBA walking t66, 39.8 -> 38.0 ms, 2 pairs of 2.
if not defined VICTORY_INDIRECT_BATCH set "VICTORY_INDIRECT_BATCH=4"
if not defined VICTORY_BATCH_HEAP_READS set "VICTORY_BATCH_HEAP_READS=1"
rem Shaders' writes into memory the title allocated as never read back by its CPU stay on the card
rem (title allocator and freer patched at load, hash-checked; ReTerryDavis/ReVIctory ee24708fee),
rem exact landing rule only (check mode: 0 changed, 0 stale): 4 Dec ABBA walking t67, 39.5 -> 36.3 ms, 2 pairs of 2.
if not defined VICTORY_RECOMP_READBACK set "VICTORY_RECOMP_READBACK=1"
if not defined VICTORY_RECOMP_LAND set "VICTORY_RECOMP_LAND=1"
rem Fewer heap calls on the submitting thread, both rounds (kept tables and Batch, presized vectors,
rem ranges joined in place; exact, check2 0 differed): 4 Dec ABBA walking t70, 35.8 -> 34.2 ms, line 30.8 -> 30.2 ms.
if not defined VICTORY_LINE_REUSE set "VICTORY_LINE_REUSE=2"
rem Memory-value waits the line stands at polled every ~10 us (yielding) up to 1 ms instead of seen
rem at the 1 ms timeout (exact: the same met test): 4 Dec ABBA walking t72, 35.6 -> 34.4 ms, 3 pairs of 3.
if not defined VICTORY_VALUE_WAITS set "VICTORY_VALUE_WAITS=2"
rem Table entries done once per list remembered on the translating threads (check 0 mismatches, alias
rem copies always redone): 4 Dec ABBA walking t73, 35.5 -> 34.0 ms (2 of 3 won, 1 even), line 30.5 -> 29.3 ms;
rem over t61/t64/t68/t73 about -0.8 ms on average.
if not defined VICTORY_TABLES_MEMO set "VICTORY_TABLES_MEMO=2"
rem Read-back targets made beside a change of title memory mapping, not stood at its lock (t78: frames over 50 ms halved).
if not defined VICTORY_TEXBACK_MAKE_NO_WAIT set "VICTORY_TEXBACK_MAKE_NO_WAIT=1"
rem Blocks the title fills whole open whole at their first fault (t78: about 90 faults and protects a frame saved).
if not defined VICTORY_GUARD_WHOLE_FIRST set "VICTORY_GUARD_WHOLE_FIRST=2"
rem Four pure jobs made while the line waits for the asking begun ahead (t78+t79: 5 of 6 pairs won, check 0 differed).
if not defined VICTORY_ASK_SHADE set "VICTORY_ASK_SHADE=1"
rem Refresh calls' tails shared: claims and big copies' parts taken by idle threads and the line (t79: line wait 5.4 -> 0.9 ms).
if not defined VICTORY_REFRESH_STEAL set "VICTORY_REFRESH_STEAL=1"
rem Camera test t83 (3 pairs of 3, 38.7 -> 35.6 ms, frames over 50 ms 75 -> 33): windows of title memory made
rem beside the shadow lock, the texture queue in 16 shards, and allocations over 256 MiB in 64 MiB sections
rem (ReTerryDavis/ReVIctory 054bf1e925).
if not defined VICTORY_LOOSE_MADE_ASIDE set "VICTORY_LOOSE_MADE_ASIDE=1"
if not defined VICTORY_TEXTURE_SHARDS set "VICTORY_TEXTURE_SHARDS=16"
if not defined VICTORY_SECTION_BIG set "VICTORY_SECTION_BIG=1"
rem The title's stores that change nothing tested first and its busiest insertq replaced (hash-checked
rem byte patches at load, Knight-HD/Tamiami 434ac25974): title guard faults 398-427 -> 142 a frame,
rem handler time on its threads 5-8 -> 2.7 ms (t85); frame 3 of 5 pairs won, mean -0.5 ms (t84, t85).
if not defined VICTORY_QUIET_FLAGS set "VICTORY_QUIET_FLAGS=1"
if not defined VICTORY_QUIET_STORES set "VICTORY_QUIET_STORES=1"
if not defined VICTORY_PATCH_INSERTQ set "VICTORY_PATCH_INSERTQ=1"
rem Card time (t86, camera test, card ms per kind): aliased R32 views read as R9G9B9E5 copied texture to
rem texture (Lesloo/longroad bd4446256a, d086e66a04): ours 6.7-7.0 -> 6.2 ms. The shadow tiles' RT cost
rem program's loop is no longer capped here at 1024 (that cap left 16x16 shadow tile staircases): the
rem translator bounds it by the program's own 12-entry array (VICTORY_TILE_BALANCE_CLAMP, on unless =0).
if not defined VICTORY_ALIAS_DIRECT set "VICTORY_ALIAS_DIRECT=1"
rem The title's stores put in beside the guard and such blocks told in their 4 KiB parts, not whole
rem (Kiloutre/kilo-nvidia 9943cc7174, eb90b2bec4; check: 0 not explained): camera test t88+t89,
rem 4 of 5 pairs won, 36.7 -> 35.6 ms, fewer frames over 50 ms.
if not defined VICTORY_STORE_BESIDE set "VICTORY_STORE_BESIDE=1"
if not defined VICTORY_BESIDE_PARTS set "VICTORY_BESIDE_PARTS=1"
rem The title's two root view setters tell each root view's size: a root view is refreshed
rem for that size only (about 140 MB a frame instead of ~5 GB). From Voidopcode/Vilocity.
if not defined VICTORY_ROOT_EXACT set "VICTORY_ROOT_EXACT=1"
rem The title's pool of one-pass render targets and buffers is the card's alone: its copies
rem are not refreshed from title memory (about 30 MB a frame). From Voidopcode/Vilocity.
if not defined VICTORY_ALIAS_POOL set "VICTORY_ALIAS_POOL=1"
rem 8 threads (not 6) for the title's bytes under flights' writes: 5 of 5 pairs, medians
rem 33.1-33.3 ms, fewer frames over 50 ms (idea: oceanport.site/SpaYco/OceanDrive fe4ccc5).
if not defined VICTORY_UNDER_THREADS set "VICTORY_UNDER_THREADS=8"
rem Shader containers not in use kept in a file of their own, read back when needed (about
rem 105 MB of RAM), and texture staging bytes let go once uploaded (zortos293/XSEmu).
if not defined VICTORY_SHADER_SPILL set "VICTORY_SHADER_SPILL=1"
if not defined VICTORY_STAGING_FREE set "VICTORY_STAGING_FREE=1"
rem DirectStorage zlib chunks decoded by libdeflate, zlib-rs where it refuses one: 1.97 -> 1.49 ms
rem a MB, the same bytes (Lucid/Darner d3b9676, a2f351d).
if not defined VICTORY_INFLATE set "VICTORY_INFLATE=libdeflate"
rem Lists keep what their alias and UAV barriers name (lobomfz e081e62): a lock on the submit
rem thread for each, 33.0 ms and 12-13 frames over 50 ms without against 33.4-34.8 and 19-43 with.
if not defined VICTORY_BARRIER_KEEP set "VICTORY_BARRIER_KEEP=0"
if not defined VICTORY_MAP_THREADS set "VICTORY_MAP_THREADS=1"
if not defined VICTORY_CARD_AWAKE set "VICTORY_CARD_AWAKE=1"
if not defined VICTORY_SHOW_AFTER set "VICTORY_SHOW_AFTER=1"
if not defined VICTORY_AMBIENT set "VICTORY_AMBIENT=0.8"
rem Dark rooms lit on the console by traced light (the prologue's common
rem room): the stand-in is raised toward a key, at most 12 times (edsuuu
rem VICTORY_AMBIENT_KEY). Set VICTORY_AMBIENT_KEY=0 to turn it off.
if not defined VICTORY_AMBIENT_KEY set "VICTORY_AMBIENT_KEY=0.3:12:room:air:geo"
rem The key's gain follows the slow mean of the light around: 2 s instead of
rem 250 ms, and only a change past 8 times (a new room) is taken at once, so
rem it no longer pumps like a nervous auto exposure as the camera turns.
if not defined VICTORY_AMBIENT_SETTLE set "VICTORY_AMBIENT_SETTLE=2000,8"
rem Out of doors the shade under roofs and trees gets a floor of the sky's
rem light (a fifth of it on ground facing up, less on walls and in creases);
rem rooms (the stencil's inside, or a screen mostly rooms) are untouched.
rem Set VICTORY_AMBIENT_SKY=0 to turn it off; 0.1 darker, 0.35 brighter.
if not defined VICTORY_AMBIENT_SKY set "VICTORY_AMBIENT_SKY=0.2"
rem Open world (runs r8a-r8e on the RX 9070 XT): texture read-backs no longer
rem wait for the mapping lock (19 ms a frame -> 0), the per-frame texture pass
rem is capped at 8 ms (trustno1), and a slot keeps its old texture of the same
rem kind up to 1 s instead of a gray stand-in (ReVIctory, vegetation flicker).
rem 14.5 -> 16.5 fps, 161 -> 122 frames over 100 ms. Set any to 0 to turn it off.
if not defined VICTORY_TEXBACK_NO_WAIT set "VICTORY_TEXBACK_NO_WAIT=1"
if not defined VICTORY_TEXSPK_PASS_MS set "VICTORY_TEXSPK_PASS_MS=8"
if not defined VICTORY_KEEP_OTHER set "VICTORY_KEEP_OTHER=1"
if not defined VICTORY_THIN set "VICTORY_THIN=1"
rem 16 parts and 96 lists joined at most: 3 Dec ABBA walking runs t52-*, 41.5 -> 39.3 ms, 3 pairs of 3.
if not defined VICTORY_JOIN_PARTS set "VICTORY_JOIN_PARTS=16"
if not defined VICTORY_JOIN_LISTS set "VICTORY_JOIN_LISTS=96"
if not defined VICTORY_UPLOAD_AHEAD set "VICTORY_UPLOAD_AHEAD=1"
rem No levels on demand: textures waited without their levels and showed black
rem walls, ceilings and faces on Series X (runs x7 against x8, 30 Nov); held
rem levels let a full card hand out small levels (cxchhh 9bbd30e1f).
if not defined VICTORY_LEVELS_ON_DEMAND set "VICTORY_LEVELS_ON_DEMAND=0"
if not defined VICTORY_CARD_BUFFERS_MIN_KB set "VICTORY_CARD_BUFFERS_MIN_KB=64"
rem Renderer ports 1, 2, 6 and 7 (avatarmanz; off by default in the runtime):
rem the constants heap read in place, descriptor stores told by the title,
rem the write guards' shared lock, the journal in parts. Run diag7 against
rem diag5 on an RX 9070 XT with 16 GB: 47.1 -> 39.1 ms a frame, 1.1 GB less
rem working set. Set any to 0 to turn it off. VICTORY_PORT_CBV=1 (port 5) is
rem left off: its first run rebuilds every shader (one crash, frames of
rem seconds in runs diag8 and diag9).
if not defined VICTORY_PORT_CONSTANTS set "VICTORY_PORT_CONSTANTS=1"
if not defined VICTORY_PORT_DESCRIPTORS set "VICTORY_PORT_DESCRIPTORS=1"
if not defined VICTORY_PORT_GUARD set "VICTORY_PORT_GUARD=1"
if not defined VICTORY_PORT_JOURNAL set "VICTORY_PORT_JOURNAL=1"
rem The title's own temporal upscaler instead of FidelityFX, which the Series S
rem profile picks and which comes out wrong here: no anti-aliasing, grainy hair,
rem and 5 fps slower (run up6: 30 fps, the title's cap, against 25 in run sk1).
rem VICTORY_UPSCALER=7 is FidelityFX again.
if not defined VICTORY_UPSCALER set "VICTORY_UPSCALER=6"
rem The title's motion blur is left out (its velocity downsample, the four
rem CS_MotionBlurDownSample programs): with the blur off in the game's menu,
rem advancedGraphics/motionBlur in its settings.xml was still true and every
rem run of 30 Nov made 51e19585b4753814 (x9 to x22). It
rem blurs by one frame's movement, so at 13 fps its smears are twice as long
rem as at the console's 30 (ProjectLeonida/mandy's launcher leaves it out
rem unless -MotionBlur; c0e16af85). VICTORY_MOTION_BLUR=1 keeps it.
if not defined VICTORY_MOTION_BLUR set "VICTORY_MOTION_BLUR=0"
rem Round 15 (30 Nov), runs g6c, g10 and g12 at the base mode, same picture:
rem shader translation that does less work on the card (the title's card time
rem 26.6 -> 23.1 ms a frame) and a submitting thread that hands more to others.
if not defined VICTORY_MOVREL_WINDOW set "VICTORY_MOVREL_WINDOW=32"
if not defined VICTORY_QUAD_GUARD_UNIFORM set "VICTORY_QUAD_GUARD_UNIFORM=1"
if not defined VICTORY_RCP_ARCP set "VICTORY_RCP_ARCP=1"
if not defined VICTORY_SUBMIT_SPLIT set "VICTORY_SUBMIT_SPLIT=1"
if not defined VICTORY_OFF_LINE set "VICTORY_OFF_LINE=1"
if not defined VICTORY_WIDE_WAKE set "VICTORY_WIDE_WAKE=1"
if not defined VICTORY_ASK_FIRST set "VICTORY_ASK_FIRST=1"
if not defined VICTORY_LAND_THREADS set "VICTORY_LAND_THREADS=6"
rem Submitting-thread cuts (1 Dec, RX 9070 XT, 120 s A/B on the same save: open-world
rem average 13.0 -> 17.8 fps, lowest 2.6 -> 15.1). Set any to 0 to turn it off.
rem Preludes and Present on the sender, the card-steps plan once, one walk per list
rem (Biskwit/VIctory-reloaded via bymsec/victory-rx580):
if not defined VICTORY_PLAN_ONCE set "VICTORY_PLAN_ONCE=1"
if not defined VICTORY_ONE_WALK set "VICTORY_ONE_WALK=1"
if not defined VICTORY_PRELUDE_OFF_LINE set "VICTORY_PRELUDE_OFF_LINE=1"
if not defined VICTORY_PRESENT_OFF_LINE set "VICTORY_PRESENT_OFF_LINE=1"
rem Refreshes: only changed 4 KiB blocks go up (mandy), a title write forgets only the
rem refreshed ranges it touches (after ScarlettPort) and flushes only what reads it (cxchhh):
if not defined VICTORY_TAKE_BLOCKS set "VICTORY_TAKE_BLOCKS=1"
if not defined VICTORY_WRITTEN_RANGE set "VICTORY_WRITTEN_RANGE=1"
if not defined VICTORY_WRITTEN_AT set "VICTORY_WRITTEN_AT=1"
rem Write watch: empty askings end early, askings hold only their pages; the landing
rem thread tells the title at its first signal (RTX3050 fork):
if not defined VICTORY_ASK_EMPTY_FAST set "VICTORY_ASK_EMPTY_FAST=1"
if not defined VICTORY_ASK_HOLD_RANGES set "VICTORY_ASK_HOLD_RANGES=1"
if not defined VICTORY_RELAY_EACH set "VICTORY_RELAY_EACH=1"
rem Card copies: only those whose CPU side changed are looked at (edsuuu), and only
rem those over the address when sending (Biskwit): "copies in the card's memory"
rem 6.3 -> 4.0 ms a frame (1 Dec A/B).
if not defined VICTORY_CARD_TOUCHED set "VICTORY_CARD_TOUCHED=1"
if not defined VICTORY_CARD_NEAR set "VICTORY_CARD_NEAR=1"
rem Refreshes the journal already said hold nothing new are dropped by a stamp before
rem any lock (Biskwit): ~6,400 a frame; VICTORY_REFRESH_CHECK=1 found none differing.
if not defined VICTORY_REFRESH_STAMPS set "VICTORY_REFRESH_STAMPS=1"
rem The ~15 s startup video ends at its first frame; story videos play (eikka).
rem VICTORY_SKIP_INTRO=0 shows it.
if not defined VICTORY_SKIP_INTRO set "VICTORY_SKIP_INTRO=1"
rem Card work (1 Dec A/B, card split): title memory goes up on the copy queue, and a
rem list's close records no statistics copy but one frame in 32: our card work
rem 9.9 -> 9.2 and 8.5 ms a frame, p95 frame 70 -> 62-67 ms with the copy queue.
if not defined VICTORY_UP_QUEUE set "VICTORY_UP_QUEUE=1"
if not defined VICTORY_LEAN_CLOSE set "VICTORY_LEAN_CLOSE=1"
rem Submitting thread, 2 Dec profile: presents no longer held to the mean interval, a sleep of
rem 6.6 ms a frame on the submitting thread; our own landings marked as held by their copies,
rem so they are not sent back up. Frame 59.8 -> 52.7 and 55.0 ms in A/B runs.
if not defined VICTORY_PRESENT_SMOOTH set "VICTORY_PRESENT_SMOOTH=0"
if not defined VICTORY_LAND_TAKEN_TITLE set "VICTORY_LAND_TAKEN_TITLE=1"
rem Refreshes, 2 Dec VICTORY_VOLUME runs: a title write opens only its 4 KiB page of a guarded
rem 64 KiB view block, and blocks landed by several copies are checked per copy: refreshes
rem 74.9 -> 56.1 MB a frame, frame 57.3 -> 54.7 ms.
if not defined VICTORY_GUARD_FINE set "VICTORY_GUARD_FINE=1"
if not defined VICTORY_LAND_TAKEN_SHARED set "VICTORY_LAND_TAKEN_SHARED=1"
rem Our card work, 2 Dec A/B with VICTORY_GPU_SPLIT: narrower waits before indirect clamps, a
rem clamp run kept across quiet syncs, no transitions back to common at list close, small sends
rem copied by one pass: ours 8.7 -> 7.2 ms, card 36.4 -> 34.0 ms, frame 56.9 -> 53.0 ms.
if not defined VICTORY_CLAMP_ENHANCED set "VICTORY_CLAMP_ENHANCED=1"
if not defined VICTORY_CLOSE_NO_COMMON set "VICTORY_CLOSE_NO_COMMON=1"
if not defined VICTORY_CLAMP_LEAD_QUIET set "VICTORY_CLAMP_LEAD_QUIET=1"
if not defined VICTORY_RUN_THROUGH_QUIET_SYNCS set "VICTORY_RUN_THROUGH_QUIET_SYNCS=1"
if not defined VICTORY_SEND_RUN_PASS set "VICTORY_SEND_RUN_PASS=1"
rem Stage 3: the title records the next frame while the card finishes this one.
rem It used to stretch skinned meshes and cloth for a frame; three fixes close the
rem paths that sent older bytes over what the card had just written:
rem   VICTORY_ALIAS_LANDINGS   pages another copy of the same memory landed into
rem                            are not sent while a flight writes them
rem   VICTORY_CARD_WRITES_HELD words sent under a flight's writes are stored only
rem                            where the card still holds the expected word
rem   VICTORY_CROSS_CARD       ranges read through one copy and written on the
rem                            card through another are copied card to card
rem Runs xd1 (fixes) / xd0 (none), ~1,000 captures each: 0 stretches seen against
rem many; 25.6 fps in the dormitory against 20.9 at stage 2 (vs2).
rem VICTORY_LATE_WAIT=2 is the slower, settled stage again.
if not defined VICTORY_LATE_WAIT set "VICTORY_LATE_WAIT=3"
if not defined VICTORY_ALIAS_LANDINGS set "VICTORY_ALIAS_LANDINGS=1"
if not defined VICTORY_CARD_WRITES_HELD set "VICTORY_CARD_WRITES_HELD=1"
if not defined VICTORY_CROSS_CARD set "VICTORY_CROSS_CARD=1"
rem Two frames in flight and the write watch asked on several threads, 2 Dec runs
rem z-base/z-base2 against s-f2/s-ask: frame 49-51 -> 46.1 (two frames) -> 42.9 ms
rem (with the asking spread), picture alike; copies spread too (VICTORY_COPY_SPREAD) were slower.
if not defined VICTORY_FRAMES_IN_FLIGHT set "VICTORY_FRAMES_IN_FLIGHT=2"
if not defined VICTORY_ASK_SPREAD set "VICTORY_ASK_SPREAD=1"
rem Root views read up to the next texture in use, not to the end of their cell (from
rem readmet3xt-lab/foxhound 0aab0c58fc): 2 Dec ABBA runs i-*, frame 45.2/44.4 -> 43.5/41.3 ms.
if not defined VICTORY_STREAM_BOUND set "VICTORY_STREAM_BOUND=1"
rem From ByBogdy/victory-bogdy (guard lock spun before sleeping, the present's list without the heaps'
rem records, one asking for a refresh's gaps, quiet textures hashed less often): 2 Dec ABBA runs k-*,
rem frame 45.5/43.6 -> 43.5/41.8 ms, copies 17 -> 14 ms, picture alike.
if not defined VICTORY_GUARD_SPIN set "VICTORY_GUARD_SPIN=50"
if not defined VICTORY_PRESENT_ALONE set "VICTORY_PRESENT_ALONE=1"
if not defined VICTORY_GAPS_ONE_ASK set "VICTORY_GAPS_ONE_ASK=1"
if not defined VICTORY_TEXTURE_TURN_MAX set "VICTORY_TEXTURE_TURN_MAX=64"
rem Committed memory remembered instead of asked of the kernel (idea of xcl-dev/xcl 3e04ddb464), card
rem copies' lists reset aside, retire once, list buffer pool, upscaler recorded later (from
rem caiocpl/victory-low-end 094c272a08): 2 Dec ABBA runs m-*, frame 42.7/44.0 -> 42.5/41.5 ms.
if not defined VICTORY_COMMITTED_CACHE set "VICTORY_COMMITTED_CACHE=1"
if not defined VICTORY_CARD_BEFORE_ASIDE set "VICTORY_CARD_BEFORE_ASIDE=1"
if not defined VICTORY_RETIRE_ONCE set "VICTORY_RETIRE_ONCE=1"
if not defined VICTORY_BUFFER_POOL set "VICTORY_BUFFER_POOL=1"
if not defined VICTORY_EXTERNAL_LATER set "VICTORY_EXTERNAL_LATER=1"
rem Steadier walking, from trustno1-coder/VIctory-NVIDIA: textures waited for on the card
rem before use (275044b021), presents paced (2bb803f758), 256 MB of mapped sections kept
rem (46a3f4be4e), 7 file workers as there: 2 Dec ABBA walking runs t36-*, frames over 100 ms 23 -> 7 per minute, longest
rem 265 -> 145 ms, median 43.4 -> 42.3 ms.
if not defined VICTORY_WAIT_RESIDENT set "VICTORY_WAIT_RESIDENT=textures"
if not defined VICTORY_PRESENT_PACE set "VICTORY_PRESENT_PACE=1"
if not defined VICTORY_DSTORAGE_WORKERS set "VICTORY_DSTORAGE_WORKERS=7"
if not defined VICTORY_SECTION_KEEP set "VICTORY_SECTION_KEEP=256"
rem Draws stop waiting for a pipeline once it goes to the driver's compiler (they were left
rem out past the frame's budget anyway), at most 60 ms a pipeline (johncitizen/VIctory-NVIDIA c7f3c36e6b, b316544ed0):
rem 2 Dec ABBA walking runs t37-*, median 44.8 -> 41.6 ms, frames over 50 ms 263 -> 113 a minute.
if not defined VICTORY_PIPELINE_SKIP_COMPILES set "VICTORY_PIPELINE_SKIP_COMPILES=1"
if not defined VICTORY_PIPELINE_WAIT_EACH_MS set "VICTORY_PIPELINE_WAIT_EACH_MS=60"
rem Mapped card windows compared in a mirror in RAM instead of read over PCIe (50 MB/s), guard
rem closes in runs over read-only gaps, landings' write-watch askings combined across threads
rem (ours): 3 Dec ABBA walking runs t41-*, median 46.0 -> 39.4 ms, frames +18%, all 3 pairs won.
if not defined VICTORY_BAR_MIRROR set "VICTORY_BAR_MIRROR=1"
if not defined VICTORY_GUARD_CLOSE_GAPS set "VICTORY_GUARD_CLOSE_GAPS=2"
if not defined VICTORY_LAND_ASK_COMBINE set "VICTORY_LAND_ASK_COMBINE=1"
rem Arenas of title memory by address left out of the kernel's askings (memory.rs tells its own
rem writes; check run t45-check: 0 untold), the first fine fault opening the parts last told,
rem our writes opening guards under the shared lock (ours): 3 Dec ABBA walking runs t44-*, t45-*,
rem median 45.9 -> 37.7 ms (t45), frames +12%.
if not defined VICTORY_MEMORY_OWNED set "VICTORY_MEMORY_OWNED=1"
if not defined VICTORY_GUARD_FINE_GUESS set "VICTORY_GUARD_FINE_GUESS=1"
if not defined VICTORY_GUARD_OPEN_SHARED set "VICTORY_GUARD_OPEN_SHARED=1"
rem The fine faults' map split in 64 and no map held across a protection change, faults opening
rem the parts seen faulting before (ours): 3 Dec runs t47-*, the handler's time on the title's
rem threads 21 -> 9 ms a frame (the fine faults' lock 10.3 -> 0.1 ms); frame median unchanged.
if not defined VICTORY_GUARD_FINE_SHARDS set "VICTORY_GUARD_FINE_SHARDS=1"
if not defined VICTORY_GUARD_FINE_PREDICT set "VICTORY_GUARD_FINE_PREDICT=1"
rem The line's thread: heads told without a wait first, joined write ranges kept, the sweep riding
rem up to 6 s for a moment with nothing in the air, fence waits going once their signal is behind
rem flights sent; one call to the queue around the card compare, clamp scratch enhanced barriers
rem (ours): 3 Dec ABBA walking runs t48-*, median 40.8 -> 37.9 ms (lane) and 38.0 ms (call).
if not defined VICTORY_LANE_LEAN set "VICTORY_LANE_LEAN=1"
if not defined VICTORY_JOIN_KEPT set "VICTORY_JOIN_KEPT=1"
if not defined VICTORY_SWEEP_RIDE set "VICTORY_SWEEP_RIDE=6000"
if not defined VICTORY_WAITS_AHEAD set "VICTORY_WAITS_AHEAD=1"
if not defined VICTORY_ONE_CALL set "VICTORY_ONE_CALL=1"
if not defined VICTORY_CLAMP_SCRATCH_ENHANCED set "VICTORY_CLAMP_SCRATCH_ENHANCED=1"
if not defined VICTORY_LOG if not defined RUST_LOG set "VICTORY_LOG=warn"
rem Opt-in, off here (ours, A/B pending): the frame limit lets the next frame
rem be prepared once the flights still on the card write nothing back into
rem title memory (the frame's tail), not only once its present has landed;
rem VICTORY_OVERLAP_STATS=1 alone only counts the limit's waits (log line).
rem     set "VICTORY_FRAMES_IN_FLIGHT_CLEAN=1"
rem Opt-in, off here (Belobug's ports):
rem   HUD overlay (FPS, frame-time graph, VRAM/RAM, CPU), F3 toggles it:
rem     set "VICTORY_PANEL=1"
rem   Title texture uploads in the submission prelude are on by default; to go
rem   back to uploads recorded in the list itself:
rem     set "VICTORY_PRELUDE_TEXTURES=0"
rem   PC FSR 4.1.2 to 3840x2160 needs AMD's signed amd_fidelityfx_upscaler_dx12.dll
rem   (FidelityFX SDK v2.4.0, Kits\FidelityFX\signedbin) in a folder of yours, the
rem   retail 1.0.2.1 executable, and VICTORY_CONSOLE=series-x instead of series-s:
rem     set "VICTORY_FIDELITYFX_DIR=D:\path\to\fidelityfx"
rem     set "VICTORY_FSR_4K=quality"   (or balanced, performance)
rem   AMD FSR 3 frame generation (foxhound): one frame made between two, about
rem   twice the frames shown. Needs amd_fidelityfx_framegeneration_dx12.dll and
rem   amd_fidelityfx_loader_dx12.dll (same SDK folder) in VICTORY_FIDELITYFX_DIR;
rem   only AMD-signed copies are loaded. With series-s and the title's upscaler
rem   it has no depth or motion: the frame between comes from the pictures alone
rem   (smearing on rain and edges). Real inputs only with VICTORY_FSR_4K.
rem     set "VICTORY_FSR_FRAMEGEN=1"
rem   The title's own dynamic resolution from a lowest height up (the title's
rem   upscaler, not with VICTORY_FSR_4K; mandy fc48622c2: 1080 to 1440 lines
rem   at a 2560x1440 output, about 13% shorter frames than a fixed 1440):
rem     set "VICTORY_DYNAMIC_RES=1080"
rem   ReVIctory's raw light slot for the typical-light tally (needs both):
rem     set "VICTORY_AMBIENT_TYPICAL=1" and set "VICTORY_RAW_LIGHT=1"
rem The console profile: series-x (the default) or series-s (VIctory.cmd's
rem launcher sets it).
rem The base mode (30 Nov): Series X, ray tracing on, FSR 4 performance, no
rem frame generation. The launcher says each choice itself (VICTORY_FSR_4K=0 for
rem FSR off, VICTORY_BVH_BUILDER=0 for ray tracing off); these apply when it does
rem not. FSR needs Series X and AMD's upscaler DLL in fidelityfx\.
if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-x"
if not defined VICTORY_BVH_BUILDER set "VICTORY_BVH_BUILDER=1"
if not defined VICTORY_FIDELITYFX_DIR if exist "%~dp0fidelityfx\amd_fidelityfx_upscaler_dx12.dll" set "VICTORY_FIDELITYFX_DIR=%~dp0fidelityfx"
if not defined VICTORY_FSR_4K if /i "%VICTORY_CONSOLE%"=="series-x" if defined VICTORY_FIDELITYFX_DIR set "VICTORY_FSR_4K=performance"
rem Ray tracing (VICTORY_BVH_BUILDER=1, the launcher's "On"): Whiplash-AMD's
rem settings, runs r12rt5/r12rt6 on the RX 9070 XT once its pipelines were made
rem (victory warm --used): 9.7 fps against 9.0, picture alike. One memory
rem view per wave, walks cut at 1024 steps, no NaN stored by trace programs,
rem the builder's geometry, late slot copies, barriers and bounded clones.
rem Set any to 0 to turn it off.
if "%VICTORY_BVH_BUILDER%"=="1" (
  if not defined VICTORY_MEMORY_WATERFALL set "VICTORY_MEMORY_WATERFALL=1"
  if not defined VICTORY_WALK_LIMIT set "VICTORY_WALK_LIMIT=1024"
  if not defined VICTORY_RT_NAN_KEEP set "VICTORY_RT_NAN_KEEP=1"
  if not defined VICTORY_BVH_GEOMETRY set "VICTORY_BVH_GEOMETRY=1"
  if not defined VICTORY_SLOT_COPY_LATE set "VICTORY_SLOT_COPY_LATE=1"
  rem The builder's barrier only where its passes meet, node reads kept near: card -3 ms, 1 Dec.
  if not defined VICTORY_BVH_BARRIER set "VICTORY_BVH_BARRIER=2"
  if not defined VICTORY_MEMORY_NEAR set "VICTORY_MEMORY_NEAR=1"
  if not defined VICTORY_BVH_CLONE_BOUND set "VICTORY_BVH_CLONE_BOUND=1"
)
if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-x"
if /i not "%VICTORY_CONSOLE%"=="series-s" if /i not "%VICTORY_CONSOLE%"=="series-x" (
  echo VICTORY_CONSOLE must be series-s or series-x. 1>&2
  exit /b 2
)
rem Series X on hosts with 20 GB of RAM or less: the title sizes its pools by
rem the console (24 GB of graphics memory asked for against 16 GB, a 2.2 GB
rem write-combined pool against 1.3 GB) and the process commits 21.5-24 GB
rem against 19.3 GB as Series S. In the open world that is 7-14 fps against
rem 18 fps as Series S, whatever the output size (runs x1 4K, x2 1080p, x3
rem 1440p against r8g, 30 Nov). Said here; the choice stays the user's.
if /i "%VICTORY_CONSOLE%"=="series-x" if defined VICTORY_HOST_RAM_GB if %VICTORY_HOST_RAM_GB% LEQ 20 (
  echo Series X on %VICTORY_HOST_RAM_GB% GB of RAM: the title's Series X memory pools do not fit; Series S uses less memory ^(at a 1080p output Series X ran 16-18 fps here, 30 Nov^).
)
rem Ray tracing: its ~3,700 pipelines are made before the game starts
rem (victory warm --used: a few seconds when made already, about 2 min after an
rem update of the shader translator or the driver); without it the first
rem minutes of a session ran at 1-4 fps. VICTORY_WARM=0 skips it.
if "%VICTORY_BVH_BUILDER%"=="1" if not "%VICTORY_WARM%"=="0" (
  echo Ray tracing: making its pipelines ^(a few seconds, about 2 min after an update^)...
  "%runner%" warm --used
)
"%runner%" run "%VICTORY_GAME_DIR%\game_scarlett_master.exe" --console %VICTORY_CONSOLE% --execute
exit /b %errorlevel%

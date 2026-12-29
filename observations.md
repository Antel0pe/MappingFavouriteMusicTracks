# Observations

## 2026-12-09

- like at least a somewhat prominent beat (drum/snare/edm style beat) like in one of one
- strong preference for higher vocals no question
- like vocal contrast? so higher tones but fluid pitch sliding while singing. not sure what the word is
- somewhat higher energy side of things vs slow lower energy
- the sing-ability is a bit of mystery like what defines that. i think being part of the chorus helps where it repeats so you kinda know what to expect but why are certain parts more sing-able than others? i guess the voice is a bit louder than the rest of the track? and it is clearer/simple lyrically? easy to hear the words?
- based on loudness i can somewhat pick up on when the chorus is and predictably generally seem to like that section in the songs that i like
- in a song that i like there are sections of the song which are WHY i like that song vs a fine component of that song but not what makes it great vs great song in spite of that piece. generally the WHY i like song are due to beat/high fluid vocals, fine components are the background track, and in spite of it are lower pitch sections that extend out, lower energy sections

## 2026-12-10

- song taste can change, i can love certain songs and loop them multiple times but get tired of them after a bit
- feel a little biased to confirm my hypothesis when listening to songs that have certain elements that i think i like. hard to objectively grade
- rated bunch of songs that i wouldn't add to playlist today
  - some of them were too slow and low energy
  - some of them were the right energy with interesting sections but they weren't interesting enough overall to add to playlist
  - sometimes they weren't very sing-able. either the words were distorted so it wasn't quite clear what they were saying or it didn't go on long enough
  - generally head bop seems to come down to beat and energy

## 2026-12-11

- hypothesis on what makes a specific section sing-able (not necessarily the whole song):
  - low enough distortion / effects that the words can be clearly heard (vocal intelligibility & foregrounding)
  - vocal gets louder and a bit higher than surrounding sections (vocal lift / contrast)
  - a reason to sing it: smooth pitch movement going up or down (legato / portamento / melodic arch) that sounds good and catchy
  - long enough duration to catch onto it and sing along (if it's only a few seconds and doesn't continue or let you at least head bop, it feels less sing-able)
  - an element of catchiness (likely driven by things like internal repetition within the phrase, predictable rhythm with small twists, open sustained vowels, and clean harmonic resolution)

## 2026-12-12

- beat needs to be between roughly 80-120bpm. middle is sweet spot
- songs dont need to start off sounding like theyre at that bpm
- bpm by itself does not define if something is a head bop. i prefer a clearer beat with something like a drum rather than something more subtle
- prefer a generally more consistent beat, the start can be a little lower energy but once it gets into it prefer minimal disruptions. there can be slowdown periods but they shouldnt completely change beat

## 2026-12-13

- refined the taste model around soft/compensatory traits rather than hard pass/fail gates — one weaker trait is fine if others carry the song (*Color Me Blue*), while stacked weaknesses sink it (*The Drive*)
- **vocal pitch floor:** E3 (`165 Hz`) is too low to separate brighter female vocals (almost every track hits ~100%); **C4 (`262 Hz`)** cleanly separates brighter female-led pop (`76–93%` on `polo` tracks vs. `13%` on male-led *What Ifs*)
- **BPM & beat consistency:** widened working target to **80–130 BPM** (`Beat This!` neural BPM), with **felt BPM** still an open question. beat consistency (`≥90%` steady in the core track, ignoring intro/outro) separates S/A favorites (`99–100%`) from looser/slower B-tier tracks (`60–74%`). brief pauses are fine; extended mid-song shifts aren't
- **instrumental pitch:** figured out a major reason *Move* (D, same artist as both S-tier tracks, 102 BPM) didn't work — its instrumental pitch center (`65–2000 Hz` log centroid) sits much lower (`238 Hz`, `55% ≥ A3`) than S/A/B tracks (`343–378 Hz`, `88–98% ≥ A3`). S/A medians also clustered tightly in `343–378 Hz` (balanced bass+chords rather than dark `<330 Hz` or thin `>400 Hz`) — worth testing on more tracks
- **deep dive on *The Drive* (D, previously 5/5 on scorecard):**
  - testing playback speed (`0.5–2.0×`) ruled out vocal/track tempo as the root cause
  - raw `vocal lift (med → p90)` gets fooled by rare 1s spikes on otherwise flat songs (*The Drive* hovers on D4 for ~3.5 minutes); **sustained chorus lift** (12s active singing windows, `p90 − p50`) catches this cleanly (`+0.2 st` vs. `+1.2–4.8 st` on S/A)
  - **vocal energy** (projected/forward pop singing `1.5–4.5 kHz` vs. soft/spoken `150–800 Hz`, measured as `%` of 8s active singing windows above floor) strongly separates S/A (`33–99%` on 6/7 tracks) from soft/spoken D tracks (*The Drive*, *Illuminate*, *Dancing On The Freeway* all `0%`)
  - ruled out raw loudness (`Mix dBFS` is a mastering/volume artifact) and raw CREPE periodicity for vocal clarity (correlated *negatively* with favorites because layered/belted pop choruses look less "pure" than bare solo voices)

## 2026-12-14

- **deep dive on *Side Effects* (D, 6/6 on scorecard):**
  - first ~66 seconds (~40% of the song) have no discernable beat; its `+2.6 st` sustained chorus lift came almost entirely from the final 15s outro (`2:16`, favorite section), not recurring choruses
  - caught a limitation in vocal energy: because it's a frequency ratio, quiet/thin vocals (*Side Effects* `1:06`) can still clear the floor without feeling big
- **re-listening to *One of One*, *Dream About You*, *Our Someday*, and *Illusion*:**
  - *Our Someday* (regraded D → C) and *Illusion* (C) turned out to be deceptively good energetic tracks that mainly miss sustained chorus lift (`+0.2–0.3 st`)
  - quiet/slow verses (~25% of a track, like *Dream About You*'s intro) are totally fine — the "flip over to Spotify" trigger is recurring high-energy payoff sections, not nonstop energy
  - *One of One* and *Dream About You* didn't feel like strained belting on re-listen, yet acoustic vocal projection (`1.5–4.5 kHz`) still jumped sharply at the exact "add to playlist" timestamps (`0:40` on *One of One*, `0:40–0:55` on *Dream About You*)
  - vocal peaks and beat drops don't always overlap in the same window (*Dream About You* builds vocals at `0:55–1:12`, then drops the instrumental at `1:12–1:30` while vocals pull back)
- **metric bake-off across all 21 tiered tracks:**
  - pure percussive/drum metrics (HPSS drum share, on-beat contrast, drum uptime) and chorus loudness contrast didn't separate tiers (`rho = -0.22` to `+0.04`) — most indie-pop tracks already have drums
  - strict same-window overlap (`drum AND vocal energy`, `rho = +0.42`) performed worse than keeping **vocal energy** (`rho = +0.48`) and **sustained chorus lift** (`rho = +0.37`) separate; their simple sum is the strongest signal so far (`rho = +0.59, p = 0.005`), and the current 6-metric scorecard correlates at `rho = +0.47 (p = 0.031)`
- **open questions / next:** test the current 6-metric scorecard blind on fresh unannotated tracks before adding more rules; remaining untested `?` slots are **felt BPM** (true `drums` stem), **vocal clarity**, and **vocal pacing**

## 2026-12-20

- **candidate metrics from `polo` section analysis (apparent in liked songs, holding off as core metrics for now until clearer how broadly they generalize):**
  - **anthemic vocal layering / doubling:** liked chorus sections often widen into stacked/doubled or harmonized vocals on the isolated vocal stem rather than staying a dry solo voice (*One of One*, *Dream About You*, *picket fence*)
  - **sing-along pace (syllabic flow rate):** steady, active vocal syllable pacing seems common across liked sections (whereas slower singing pace stood out on *Over That*), though uncertain how universally required it is across different song styles
  - **song dynamicity / evolving elements:** rather than a narrow "chorus loudness lift" rule, having enough dynamic variation across elements (shifts in pitch, loudness, arrangement/texture) to keep the song feeling fresh and moving rather than static throughout seems relevant

## 2026-12-28

- **unseen pop radio review — three distinct failure modes beyond "bright vocal pop":**
  - **missing punchy beat:** *KATSEYE — Animal* (`150 BPM`, lowest low-end kick share `0.523` of the group) fooled both `CLAP`/`MERT` (`0.94–1.00`) and raw `beat_presence` (`91%`) even though it felt mostly vocal with little present beat
  - **"anxiety energy" vs. "bop energy":** *Dallin Dance — Stuck in Traffic* (`142.3 BPM`, erratic `std 5.4`, flat brickwall loudness `full_std 0.102`, patchy `beat_mean 61%`) felt too frantic/anxious despite a nice section around `0:50`. `CLAP`/`MERT` scored it `0.91–1.00`, while **6-metric LogReg rejected it at `0.02`**
  - **EDM skew vs. pop songcraft:** *Nicholas Ngai — You'll Find Me* (`103 BPM`, very thin/bright `596 Hz` instrumental pitch center, sparse `beat_mean 55%`, low `drum_rms 0.126`) leaned too EDM. `CLAP`/`MERT` scored it `0.98–1.00`, while **6-metric LogReg rejected it at `0.15`**
  - **good-not-great boundary:** *KAKI — Back Of My Mind* (`83 BPM`, `419 Hz` inst, `6met 0.41`) and *Terrian — Big God* (`83 BPM`, `354 Hz` inst, `6met 0.98`, `MERT-95M mean+max 0.41`) both sit on the slow `83 BPM` edge — solid tracks, just missing something
- **spontaneous distracted Alt-Tab hit — *Lil GG — One Night* (`118.0 BPM`, `351 Hz` inst center):**
  - heard passively while working; nodded subconsciously earlier, then Alt-Tabbed at the final chorus around **`2:30`** and looped 3–4×
  - **high vocals (`C4+`) are NOT a hard requirement:** *One Night* scored **`0.0`** on `vocal_pitch_floor` across every single window (`F#3` median, `E3` chorus), dropping its rule-based `Mean6P80` to `65.9`, yet **6-metric LogReg still scored it `0.82`**, `MERT-95M mean+max` scored **`0.85`**, and `CLAP` mapped it straight to *Lost Stars — Text You Back* (`sim 0.913`, A-tier), *Dream About You* (S-tier), and *One of One* (S-tier)
  - **progressive escalation at `2:30`:** drum hit density builds steadily from `~1.0/s` (`0:00–0:40`) → `~2.1/s` (`0:40–1:40`) → **`3.0–3.2/s` (`2:20–2:50`)**, peaking at **`2:30–2:40`** with a `tone=100` surge and a sharp Whisper clarity drop (`100 → 24`, consistent with layered/stacked chorus vocals)
  - **ground-truth insight:** passive/distracted listening (where nodding turns into an Alt-Tab, especially as a late escalating chorus hits/ends) may produce much cleaner labels than active first-60s critical grading




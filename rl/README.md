# rl: training against the battle backend

| File | What |
|---|---|
| [engine.py](engine.py) | `EngineBattle`: one battle in the external backend program (see its docstring for the protocol and how to configure it). Tracks plays still on their way (their slot and elixir count as spent). |
| [env.py](env.py) | `ClashEnv` (Gymnasium, single agent vs an opponent callable) and `TwoPlayerEnv` (both sides act). Observations, action masks and rewards are computed here in Python from the backend's state. |
| [agents.py](agents.py) | `RandomAgent` and the rule-based `HeuristicAgent`, `play_match`, `evaluate` (win rate, alternating sides). |
| [decks.py](decks.py), [cards.py](cards.py), [cards.json](cards.json) | the playable cards, deck validation, and the deck pool (archetypes, decks fetched by `tools/fetch_decks.py`, random decks). |
| [model.py](model.py) | `ClashNet` policy/value network (factorised policy: action type, then a tile map per hand card) and `TorchAgent`. |
| [exam.py](exam.py) | the fixed exam: the same 200 battles every time, scored with a 95% interval (`tools/exam.py`). |
| [replay.py](replay.py) | battle frames for the viewer, and saving a training run's battles (`--watch`). |
| [placement.json](placement.json) | where cards can go, measured on the backend by `tools/probe_placement.py`. |
| [effects.json](effects.json) | the game's unit tags, every buff by what it does, and each spell area's life; written by `tools/make_effects.py`. |

## Observations and actions

* **Observation (dict), from the acting player's side** (the board is mirrored for team 1):
  `grid` (10 x 32 x 18 tiles: own/enemy HP of ground, air, building and tower units, plus unit
  counts), `units` (64 x 25 per-unit features: position, HP, kind, state, attack clock and load,
  target offset, movement, and flags for spells in flight, spell areas and units underground),
  `unit_ids` (a hashed id per unit name), `hand` (4 hand cards + the
  next one), `cycle` (3: its own cycle after the next card, from the cards it played last; unknown
  until it has played that many), `opp` (8: the opponent cards seen so far, see below), `scalars` (27: elixir, clock,
  crowns, tower HP, hand costs and readiness, unit counts, the opponent's counted elixir),
  `plays` and `play_ids` (32 x 8 and 32: the play history, see below), `unit_fx` and `unit_bits`
  (64 x 36 and 64 x 2: the effects on each unit, see below), `unit_state` (64 x 17: each unit's
  timers and card state, see below).
* **Effects on units** (`Effects` in env.py, `UnitFx` in model.py): for every unit in the list,
  what its buffs do to it - stopped (frozen, stunned, snared), slowed or sped up and by how
  much, the same for its attack speed, taking damage over time (Poison, Earthquake), healing,
  invisible, hitting harder or weaker, taking less or more damage, cursed (dying leaves a unit
  for the other side), pulled (Tornado), a clone, charmed, grown - with the time left of what
  stops it and of its longest buff; its shield's HP; and for a spell area the share of its time
  left. Buffs are read by what they do (the game's own buff columns, all 173 buffs, in
  `effects.json`), not by name, and one that does none of these still shows as "other". With
  them come the unit's game tags as the game's own 62-bit word (charging, dashing, jumping, a
  king asleep or waking, has a shield, untargetable, no damage, forced to the ground or the air,
  captured, deflecting, casting an ability, ...) and its state number (idle, walking, attacking,
  dashing, deploying, underground, the Fisherman's hook states), where `units` only said
  walking / attacking / deploying / other. An enemy underground shows only that it is. In the
  network they are added to each unit's features before the units look at each other, through a
  last layer that starts at zero (`ADDED_LAYERS`). Logged as `use_effects`. Added 2026-12-02:
  until then a frozen troop, an invisible Royal Ghost or a Dark Prince's shield looked like any
  other unit. Four more came a little later the same day, into inputs kept free for them
  (`FX_RESERVED`: the network's weights on those start at zero, so filling one in changes no
  play): how far an Inferno Tower / Dragon has ramped up on its target (from its attack clock,
  by which the game picks the damage stage: 2 s and 4 s on one target) and the share of its
  deploy time a unit still has to wait, whether a unit is a spawner (Tombstone, Witch, Goblin
  Hut, Furnace, an Elixir Collector) and the time to its next spawn or elixir (the game's own
  countdown, which the battle program now prints as a sixth field of its `F` line). Then
  three more (from run3 ~13350): the damage already on its way to a unit from homing shots, as a
  share of its HP, and when it lands (the game keeps this count itself, so shooters skip a
  target that is about to die), and for a troop enchanted by a Rune Giant how close its next
  attack is to the third one, which gets the extra damage. The Rune Giant only enchants when
  its target filter is in the game data the battle program loads (the game ships it in a
  separate asset bundle; `tools/parity/host/add_rune_giant_filter.sh`, local, adds it). A
  building's life left needs no input: it runs down as HP, which `units` has.
* **Unit timers** (`UNIT_STATE` and `unit_timers` in env.py, `UnitState` in model.py): what the
  game keeps in a unit's live actions, read by kind of action so it works for any card that uses
  one (the battle program's `R` line): the time to its soonest repeat and the share of its
  interval left (an `Interval`: an evolution's pulse, the Ice Wizard hero's cube, the Furnace's
  fire spirits), its longest timed effect's time and share left (`WithDuration`: a king tower
  waking up, a hero ability's run, the bar timers heroes show), a quest bar's fill and stage
  (`TimerQuest`, the Mini P.E.K.K.A hero's), 1 while it waits to switch on (`WaitToActivate`: a
  king asleep), and for a champion or hero its ability's cooldown share and charges (the
  player's ability components). Then the card-specific state the game keeps in its own kinds of
  action, still read by kind rather than by card: the soonest cooldown and its share left (the
  Hunter evo's net, the Rune Giant's buff, the Dagger Duchess's next dagger), charges left of the
  most (the Duchess's daggers, the Musketeer evo's ammo), one-time uses made of all (the Goblin
  Drill evo's resurfacings) and a build-up bar (the Royal Chef's cooking). Last, the game's
  named per-unit variables (the battle program's `V` line, keyed by the name's Java hash with the top bit cleared;
  `UNIT_VARS` lists the ones that matter): a counter's share of its top (the Inferno Dragon
  evo's lock-on count, the Princess evo's every-other shot, the Mega Knight evo's uppercut
  turn, the Electro Giant evo's level drain, the Little Prince's attack count...), a variable
  timer's time left, and how many yes/no ones are on (the Wizard hero flying...). Purely
  visual variables are left out. Effects at an HP level (the Cannon Cart's, the Giant evo's)
  need no input: they follow from HP, which `units` has. Repeats faster than 0.5 s (visual timers) and "timed effects" of a
  minute or more (the game's "for good") are left out. Added at run3 ~13800 as its own layer that
  starts at zero (`ADDED_LAYERS`), logged as `use_timers`. Run through the 20 archetypes, only
  the king towers (asleep, then waking up) carry any of this: the rest is for champions,
  evolutions, heroes and tower troops when their decks come in. The
  ability button is the `ABILITY` action: the battle program sends the game's own ability command
  (type 0xbd, the same one the client sends: no spot to aim, the game checks cooldown, charges
  and elixir and lands the press about 1 s later, like a card), and the action is offered only
  when the game's own check of the button passes (`R` line `ab_check` 0, with no press on its
  way) and the ability's elixir is free (`EngineBattle.ability_units` / `use_ability`); with two
  abilities (a player has two slots) it presses the first the game takes. The input
  `ability_ready` says which unit's button is live. In this game version most champions' and
  heroes' abilities have one charge per deploy (MaxCharges 1); a few have two, or a cooldown. The
  20 training decks have no champion or hero, so the action is never offered there and nothing
  changes for them; the bot presses an ability once an enemy is within 5 tiles of the unit.
* **Play history** (`PlayHistory` in env.py, `PlayHist` in model.py): the last 32 plays of both
  sides, newest first, each with its card, whose it was, the tile it was played on (in the
  player's own view), how long ago (on a 5 s and a 60 s scale) and, for its own, whether it is
  still on its way. The battle keeps only card and tick per play, so the env notes the place when
  it sends one. A player knows its own plays from the moment it sends them (one that is refused or
  never lands is forgotten again) and the opponent's from when the card comes out, ~1 s after it
  was sent, with its place, as the game shows it. Their Miner or Goblin Drill is listed at once but
  without a place until it has come up (a mirrored one shows its target, as on the board). In the
  network the plays are summed up and added to the trunk's output with a last layer that starts
  at zero, so a network from before it loads and plays as it did (`ADDED_LAYERS`). Logged as
  `use_history` (the share of its move odds that moves without it). Added 2026-12-02: until then
  it saw of the past only which cards had been played, not where or when.
* **Hidden as in the game:** an enemy travelling underground (Miner, Goblin Drill) shows where it
  is (its trail) and how it moves, not its target or HP. Its path is not a straight line: the
  engine routes it by the bridge on its side first (measured: up to ~4 tiles off the straight
  line), so many targets share the first half of the trail. Spells in flight from the king
  tower (Arrows, Fireball, Goblin Barrel, Rocket, Snowball) fly in a straight line at a constant
  speed and show their position, movement and landing spot, as their effect does in the game.
  A mirrored Miner or Goblin Drill shows where it will come up, as its effect does in the game.
  Spell areas (Poison, Freeze, Tornado, Graveyard, ...) show where they are. The player is woken
  when one of these is played and again when it hits or surfaces.
* **What it knows about the opponent** is what a player who counts would know, worked out from
  the cards the opponent plays (`OpponentView`), never read from their side of the battle:
  their last four plays in order (those are at the back of their cycle; the oldest of them is
  the next one back into their hand), the other cards seen so far (in their hand), and an elixir
  count (both start equal, both gain at the rate the player sees for itself, each play costs
  what the card costs; an Elixir Collector of theirs gives them +1 318 ticks after it lands, every
  300 after that and once more when it's gone; each piece of the player's own Elixir Golem that
  dies gives them 1 or 0.5, see `ELIXIR_ON_DEATH`). Cards they haven't played yet, including the
  starting hand, are unknown.
* **Actions (2,317, discrete):**

  | Action | What |
  |---|---|
  | `0..6` | wait 1, 2, 3, 5, 10, 20 or 40 ticks (`WAITS`), then decide again; something happening ends it sooner |
  | `7` | ability (not used yet, always masked) |
  | `8..11` | save up for the card in hand slot 0..3 (until its cost is free to spend; offered while it can't be paid for) |
  | `12` | save up to 9 elixir (`BANK`; offered under 9) |
  | `13 + slot*576 + row*18 + col` | play a hand slot on a tile now; decides again on the next tick |

  Saving up makes "build up to a Golem" one decision: with only waits, every card becoming
  affordable asked the player again, and an AI that had learned to spend at ~3 elixir never reached
  an 8-elixir card. While saving, only threats wake it: what it saves for being free to spend, an
  enemy crossing onto its half or appearing / coming up there, damage to one of its towers, one of
  its units dying; not a card played on the far side, a new enemy unit there or a card becoming
  affordable. The bank is 9, not 10, and a normal wait's "full elixir" wake is at 9 too
  (`FULL_WAKE`): a card takes its elixir only when it lands ~1 s after it is sent, so a player
  woken at 10 wastes what the bar gains meanwhile (0.35 elixir, 0.7 in double elixir).
  History: run3 got save-ups to 6, 8 and 10 elixir at update ~1625 (every event still woke them:
  they rarely reached 8, and Golem was never played), then these at ~1940. Networks saved with
  either older layout load (`ClashNet.load_state_dict`, `upgrade_state_dict`). The backend's
  "wake" takes a negative level for a player saving up (tools/parity/host/scen.c woke).
  `wait_action(ticks)`, `save_action(slot or None)` and `play_action(slot, col, row)` build the indices (`WAIT` is the usual
  10-tick wait, what the rule-based bots use), and `tile_mask(mask, slot)` reads the tiles a slot
  may go on. Every tick can be reached: a play on a later tick is a wait (or a few) and then a
  play, and if something happens during the wait the player decides again.

  Every wait ends early when something happens the player may want to answer: a card played by
  either side, a new enemy unit, an enemy crossing onto its half, damage to one of its towers,
  one of its units dying, a card in its hand becoming affordable, full elixir, or the first tick
  plays are taken (tick 90; earlier plays are dropped, so the mask doesn't offer them).
  `wake_on_events=False` turns that off. Each player has its own next decision tick; a step runs
  to the earliest one and `info["acting"]` says who decides.
  `action_masks()` marks the legal ones by the game's own checks, which the backend runs
  (tested: masked plays are never refused):
  * **Where** (`EngineBattle.zones`, the backend's "zones" command): for every card in hand and
    every tile, the game's drop check (the one the client uses to put a dragged card's ghost on
    the spot the play will use, or mark it invalid) and the server's position check. A
    tile is offered when the drop stays where it was aimed. That is every card's rules as the game
    has them: troops on the own half up to the front row, the 6 back-row tiles behind the king,
    nothing on a tower's or a building's tiles, a 3x3 building only where its whole footprint fits,
    with an enemy princess tower down that side's bridge tile and four rows past the river, the
    Log on its own half, Miner and Goblin Drill anywhere off the water and the towers, other
    spells anywhere. Tesla and Goblin Drill (2x2) are dropped on a tile's lower-left corner in the
    player's view. `tests/test_rl.py` (test_drop_zones*) pins these down.
  * **Elixir**: the game's own figure (`Player.spend`, what the play command checks a card's cost
    against: the bar, less plays on their way and what the last plays hold back for ~3 s), less
    plays sent since; the backend wakes a waiting player when one of
    its cards becomes affordable by it. A refused play (`EngineBattle.refused`) frees its card at once.
  * **Mirror** plays as its player's last card (one more elixir): the game's check covers its
    tiles; it isn't offered before a card has been played.
  * **When**: not before tick 90, and not once the backend stops taking plays: a king tower
    down, after tick 3600 with unequal crowns, or after tick 6000 (the end of overtime; the
    tiebreak follows).
* **Rewards** (`RewardConfig`): +1 win / −1 loss / −0.5 draw (for both sides) at the end. Equal
  crowns are decided by the lowest tower's HP, so a draw is a stalemate where both lowest towers
  are level, usually untouched; the penalty pushes both players away from it. That is all by
  default: losing tower HP to win is fine. Optional shaping terms (off): tower damage (enemy tower
  HP fraction removed minus own lost), crowns, time spent at full elixir.

## Training

`python -I examples/train_selfplay.py --smoke` checks the whole loop; a real run uses more
workers and iterations (`--help`). Each environment keeps one backend process.

* **Who runs what** (`rl/infer.py`): the worker processes only play battles and never load
  PyTorch (it sets aside ~1.4 GB of memory per process, which grew the Windows page file to tens
  of GB with 14 workers). They hand the observations of the players deciding to the main process
  through shared memory and get the moves back; the main process picks them for all workers at
  once on the GPU, replaying a recorded CUDA graph of the network (one launch instead of ~50).
  Each worker asks for one battle's moves while it runs its other battle. Measured with 14
  workers: ~1,600-1,900 decisions/s (1,150-1,300 with each worker running the network on the
  CPU) and ~6 GB set aside instead of ~25 GB. The exam (`rl/exam.py`) works the same way.
  The move-picking has its own GPU stream, at the highest priority the GPU gives
  (`PolicyServer.own_stream`, since 2026-12-02; `CRNOSTREAM=1` puts it back on the default one).
  The learning step runs on the default stream, and while both shared it every answer queued
  behind the learning step's work: measured on run3, battles played at 47-53% of their speed
  while a learning step ran (the next batch is played during it, `--overlap`), the server thread
  waiting for the GPU 63% of the time against 44% between steps, with nobody holding Python's
  lock 81% of the time. Not yet measured with the stream on. A saved policy's weights are copied
  into the network its graphs were recorded on only when a different one is asked for (they were
  copied before every answer: 15-28% of the server thread's time with an exam running).
* **Stages** (`--stages`, default `0.5=random@0.2:0.95,1=heuristic:0.95,2=heuristic:0.9;archetypes:Hog 2.6 Cycle|Classic Log Bait|Golem Beatdown|X-Bow 3.0`,
  each `name=opponent:pass score[;decks]`; `vs:MINE/THEIRS` gives the learning side its own decks).
  `--stages with-1.5` (run3 uses it) adds stage 1.5 before stage 2: mirror battles of the 4
  archetypes (each battle draws one and both sides play it), so 90% measures play rather than
  which deck is stronger. Added when run3's stage 2 sat at 40-50%. A first version kept the AI on
  Hog 2.6 against the bot's 4 decks, but that was nearly unwinnable: the bot's own Hog 2.6 beat its
  Golem Beatdown 0/12 and its Log Bait and X-Bow 2/12 each (the AI got ~35% there, 0-5% vs
  Golem). Stage 2's mixed matchups have the same lopsided decks, so its 90% may need to become a
  mark relative to bot-vs-bot. The stage is saved by name in trainer.pt. 70% of the battles
  (`--opponents stage:0.7,self:0.2,snapshot:0.1`; 50/30/20 until run3 update ~1740, when with 4
  decks each got ~2 bot battles an update and most old snapshots were from the Hog-only stages)
  are against the current stage's opponent, with
  that stage's decks (`--decks` when it names none), and the exam tests every snapshot against it
  with those decks; once a snapshot saved in the stage scores its pass mark the run moves on by
  itself (saved in trainer.pt, logged as a `note` line; the workers and the exam switch decks with
  it). A run resumed with a stage added after the one its log says it passed moves on to the new
  one. Stage 2 (each side draws one of 4 archetypes) passes at 90%: with different decks some
  matchups favour the bot's deck (heuristic vs heuristic, Golem Beatdown beat X-Bow both ways).
  The heuristic plays any deck by card kind and cost (spells only on 3+ bunched enemies, so a bait
  deck's Goblin Barrel is mostly held back). Stage 0.5 is a random bot
  that plays a random card on 1 decision in 5 (a new AI wins ~60% against it; against the plain
  5% random bot it wins 95% from the start, against the heuristic 0%), so the AI gets wins to
  learn from before it meets the heuristic in stage 1. (run2, against the heuristic from the
  start, won ~1% and learned nothing from its results.) The snapshot that passes a stage is
  copied to `runs/snapshots/<run>_stage<N>_passed_<snap>.pt` with a line in
  `runs/snapshots/index.jsonl` (score, update), kept for good: the league and the exam only look
  at a run's own folder. Passes the run didn't get to copy (it stopped first) are copied at the
  next start. Only passes go there: a stage's best kept without a pass, or a copy to roll back to,
  stays in the run's own folder (`runs/run3/rollback_snap_021900.pt`, with a line in its `kept.jsonl`).
* **Exploration bonus, as a floor** (`--ent 0.01 --ent-floor 0.4`): it counts only the choice
  (wait / ability / which card), not the tile, and only pushes while the choice entropy is below
  the floor (logged as `floor_on`, the share of minibatches it pushed in). It keeps the AI from
  narrowing into one habit (always wait, always the same card); above the floor wins alone shape
  the play. 0.4 is a bit under a fresh network's (~0.42-0.47: it starts out mostly waiting).
  A constant bonus (`--ent-floor none`) drifted both times: over all 2,312 actions (run2, 0.01) a
  card has hundreds of tiles against 7 waits, so it rewarded playing cards as often as possible on
  scattered tiles (~90 cheap cards a battle, no Hog Rider); on the choice only (run3, 0.005) it
  still pulled toward playing a card on ~4 decisions in 11, and with only a few battles' results
  per update to push back the AI went from 84% to 49% against the random bot in ~120 updates (cards
  per battle 43 -> 58), before its losses pulled it back to ~83%. The policy explores anyway: it
  samples its moves, it doesn't always take its top one. Settings aren't saved with a run: a resume
  uses what its command line says (or the defaults).
* **Card floor** (stored, off: `--card-floor 0.01 --card-coef 0.01` turns it on): when a card is in
  hand and playable, the AI keeps at least a 1% chance per decision of playing it (per card,
  averaged over a minibatch, pushed in log terms); above that wins alone decide. Against cards it
  went off early and so never learns to use (run3: Fireball 0.1, Cannon 0.4 a battle in stage 1;
  Golem 0.5, Lightning 0.3 in stage 2): its first random tries wasted elixir, so it stopped trying.
  Logged as `cards_low` (cards below the floor). The entropy floor can't catch this: the overall
  spread stays healthy while one card is dropped.
* **Save floor** (`--save-floor 0.02 --save-coef 0.01`; off by default since run3 update ~4510, when
  it hadn't acted in 150 updates): on decisions where a card
  in hand can't be played yet and a save-up is offered, the AI keeps at least a 2% chance of saving
  up (averaged over a minibatch, pushed in log terms); above that wins alone decide. The card floor
  never counted a Golem (only playable cards count, and an AI spending at ~3 elixir never has 8),
  and the save-ups died out on their own (14 -> 4 a battle in ~110 updates: saving wasn't yet
  followed by a good play). Logged as `save_on` (share of minibatches it pushed in).
* **Big-card floors** (`--big-save-floor 0.05 --big-play-floor 0.10 --big-floor-coef 0.01`; off by
  default since run3 update ~4510: Golem was played ~40% and X-Bow ~75% of the time once affordable,
  far above the floors, which by then mostly pushed situational spells like Rocket; big =
  `--big-card-cost` 5+ elixir): for each big card in hand, averaged over a
  minibatch: while it can't be paid for and saving up for it is offered, at least a 5% chance of
  "save up for this card"; while it can be played, at least a 10% chance of playing it. Pushed in
  log terms below the floors; above them wins alone decide. Logged as `big_save_low` /
  `big_play_low` (big cards under each floor) and `big_plays` (5+ cards played per battle). Added
  at run3 update ~2810: it had never played a Golem and rarely an X-Bow; the general save floor
  mostly brought saves to 9, the card floor's 0.5% hardly ever tried an 8-elixir card once it could,
  and the big-card damage reward had nothing to reward.
* **X-Bow placement floor** (`--xbow-floor 0.3`; off by default since run3 update ~3650, when the
  position features had taken it past 80% in range on its own; `xbow_in_range` is now measured
  with the other placements, counting only enemy towers still standing): when it could play
  an X-Bow on a tile that reaches an enemy tower (within its 11.5-tile range plus the tower's
  radius: on the own half the two rows before the river), at least 30% of the chance of playing it
  goes to such tiles; above that wins decide where. Logged as `xbow_in_range`. Added at run3
  update ~3290: it played X-Bows mid-field or at the back, none in range, so it never saw one work
  (X-Bow mirror exam down to 9-17%). Its push has its own strength, `--xbow-coef 0.05`: at the
  other floors' 0.01 run3 stayed at 15-20% in range for 90 updates (then fell toward 10%), the win
  signal pushing back as hard; raised at update ~3440. It still stayed at 12-20%: about chance
  (30 of the 232 building tiles are in range, 12.9%). The tile head could not tell empty tiles
  apart: it scored a tile from the units within about a tile of it and a summary that was the
  same for every tile, with nothing saying where the tile is. So it now has learned per-tile
  position features (`TilePos` in rl/model.py, 8 per tile, starting at zero: an older network
  loads and plays as before, see `upgrade_state_dict`; a saved optimizer gets no history for them).
* **Big-card damage reward** (`--big-damage W --big-from U --big-fade N`, off by default): a
  temporary bonus for tower damage done by the learner's own cards costing 5+
  (`RewardConfig.big_damage`): their units (Golem and its Golemites, X-Bow, Balloon, Three
  Musketeers...: a damaged tower's loss is split evenly among the units attacking it, and the big
  cards' share counts) and their spells (Rocket, Lightning...: damage no unit was dealing, within
  4 s of a big spell leaving the hand), as a fraction of the enemy's total tower HP. The weight
  starts at update U and fades linearly
  to 0 over N updates; logged as `big_w` and `big_dmg`. It bends the wins-only reward for that
  stretch, to give the AI a reason to try its big cards: run3 never played a Golem (even with 8
  elixir and the Golem in hand it spent elsewhere). Not a general tower-damage bonus, which would
  pay as much for chip damage with the cards it already plays. Measured, bot vs bot: Golem units
  10-24% of the enemy's tower HP per battle, X-Bow 14-23%, Log Bait's Rocket ~1%.
* **The win prediction knows the opponent's kind** (obs `opp_kind`, set by the trainer for the
  learner's side): only the value head reads it, never the policy, which still sees only what a
  player sees.
* **The exam runs inside training** (`--exam-workers 2`, 0 = off): every saved snapshot plays the
  fixed 200 battles against the heuristic, newest first, on the training run's own GPU network
  server (one copy of PyTorch and the network on the GPU, not two). Results go to
  `runs/<name>/exam.jsonl` (what the viewer shows) and are printed as `{"exam": ...}` lines.
  Stopping training calls the exam in progress off; that snapshot is scored after a restart.
  `CRTIMING=1` prints where workers and the server spend their time; `CRNOGRAPH=1` turns the
  graphs off, `CRNOSTREAM=1` the server's own GPU stream.

* **Discount:** `--gamma` and `--lam` are per second of battle time (decisions are unevenly
  spaced: a wait of 2 s is discounted like eight 0.25 s steps). `--gamma` 0.996 halves every
  ~3 minutes, so the result at the end reaches back over the whole battle. `--lam` 0.98 (how far
  back real outcomes reach before the win prediction stands in for them: 40 s later still counts
  45%); it was 0.81 (~5 s) until run3 update ~1740, too short to link saving up (~15 s) or a
  Golem's walk (~20-30 s) to what they bring (run3 learned only short-term play: spend at ~3
  elixir, react), then 0.95 until ~2190. A longer reach is noisier, so from then on the batch is
  1.5x (`--steps 1536`; 2048 brought Windows to 31.4 of its 31.9 GB commit limit).
* **Batch and step:** 14 workers x 2 battles, `--steps 1536` rounds each (1024 until run3 update
  ~2225): ~11,500 decisions and ~25 finished battles per update, about 5 s. `--lr 1e-4`; an update stops early once
  the policy is `--target-kl` (0.03) away from the one that played the batch.
* **The log** (`runs/<name>/log.jsonl`, one line per update) has, besides the losses:
  `win_vs_heuristic` / `win_vs_self` / `win_vs_snapshot` from the league's battles, `ep_s`
  (battle length), `plays` (cards the learner played per battle), `refused` (plays the backend
  refused: should stay 0, anything else means the action mask is off), `crashed` (battles whose
  backend died: dropped, not counted) and `problem` lines when a worker was replaced.
* **Stopping and failures:** Ctrl+C (or a kill, or a power cut) loses at most one update:
  `trainer.pt` is written whole after every update and the same command resumes. A backend that
  dies ends that battle without a result and is replaced; a worker that dies, fails or stays
  silent for `--stall-timeout` seconds is replaced and plays its part again.
* **Curriculum:** `--decks` picks the stage: `mirror:Hog 2.6 Cycle` (default), then
  `archetypes:A|B|C|D`, `archetypes`, `pool`. `--opponents` sets the league mix (default
  `heuristic:0.5,self:0.3,snapshot:0.2`), `--tower-damage` an optional shaping weight (default 0: wins only).
* **Exam:** `python -I tools/exam.py runs/<name>/latest.pt` (200 fixed games vs the heuristic),
  or `--watch runs/<name>` to score snapshots as they appear, newest first (appends to
  `runs/<name>/exam.jsonl`). A snapshot is saved every `--snapshot-every` (50) updates.
* **Speed:** with the backend's `wake` command a wait is one round trip instead of one per tick
  (`fast_wake`, on by default; decisions identical to the tick-by-tick path).

## Watching battles

`python -I tools/viewer.py` plays battles on the backend and shows them at
http://localhost:8765: board, units with HP and targets, projectiles and spell areas, elixir,
hands and the cards played, under the names players know. Battles are recorded tick by tick as
fast as the backend goes and played back smoothly at the speed you pick (0.25x to 32x), with a
timeline, pause / step, and a list of the last 30 battles. `--p0` / `--p1` take `heuristic`,
`random` or a saved policy (`runs/<name>/latest.pt`, reloaded every battle); `--deck0` /
`--deck1` pick archetypes.

`python -I tools/viewer.py --run runs/<name>` shows the battles a training run is playing (one
worker saves its battles to `runs/<name>/live/` unless `--no-watch`), by default at "training
pace": as fast as training played them.

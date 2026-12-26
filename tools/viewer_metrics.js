// The viewer's graphs, by section: [section name, [graph, ...], what the section shows].
// tools/viewer.py puts this into the page, and an open page swaps in a changed copy by itself
// within ~5 s (no refresh), so a graph added or taken away here shows up live. One array
// literal, nothing else: the page reads it as an expression.
[
  ["Progress", [
    {key: "exam15", optional: true, exam: "heuristic", decks: "mirror:Hog 2.6 Cycle|", starts: "1.5", until: "1.5", label: "Exam vs heuristic, 4 mirrors", fmt: v => pct(v), desc:
      "Stage 1.5's score: 200 battles against the rule-based bot, both sides with the same deck (one of 4 archetypes), so it measures play rather than deck strength. Pick a deck to see its own score and mark."},
    {key: "exam2", exam: "heuristic", decks: "archetypes", starts: "2", label: "Exam vs heuristic, 4 decks", fmt: v => pct(v), desc:
      "Stage 2's score: 200 battles against the rule-based bot, each side with one of 4 archetypes. Each pairing's mark allows for the matchup; it passes at the average, with each deck at its own mark less a margin for luck."},
    {key: "exam_human", exam: "frozen", vs: "human_copy", decks: "families:", n: 27, label: "Exam vs the human-taught AI", fmt: v => pct(v), desc:
      "Each snapshot against the human-taught AI it started from: every family against every family once a side (1458 games), both playing as for real. Above 50% it is better than its start. Passes when the last 3 exams average the dashed line."},
    {key: "held_exam", yard: "score", log: "held_exam", optional: true, label: "— on decks it never trains with", fmt: v => pct(v), desc:
      "The same opponent, on real players' decks kept out of its training. Rising with the exam: it gets better at the game, not just at the decks it practices."},
    {key: "exam8", exam: "frozen", vs: "stage7", decks: "families:", n: 27, starts: "8", label: "Exam vs its stage 7 self", fmt: v => pct(v), desc:
      "Stage 8's score against its frozen stage 7 self (snapshot {snap8}): every family against every family once a side (1458 games), both sides playing as for real. Passes when the last 3 exams average the dashed line, every family meets its mark once and the Bot check holds."},
    {key: "exam7", exam: "frozen", vs: "stage6", decks: "families:", n: 27, starts: "7", label: "Exam vs its stage 6 self", fmt: v => pct(v), desc:
      "Stage 7's score against its frozen stage 6 self (snapshot {snap7}): each family against its 20 decks once a side. Passes when the last 3 exams average the dashed line, every family meets its mark once and the Bot check holds."},
    {key: "exam6", exam: "frozen", vs: "stage5", decks: "archetypes:Hog 2.6 Cycle|Classic Log Bait|Golem Beatdown|X-Bow 3.0|LavaLoon",
     n: 20, starts: "6", label: "Exam vs its stage 5 self", fmt: v => pct(v), desc:
      "Stage 6's score against its frozen stage 5 self (snapshot {snap6}): every pairing of the 20 decks once a side. Passes when the last 3 exams average the dashed line, each deck reaches its mark in one, and the Bot check holds."},
    {key: "exam5", exam: "heuristic", decks: "archetypes:Hog 2.6 Cycle|Classic Log Bait|Golem Beatdown|X-Bow 3.0|LavaLoon",
     n: 20, starts: "5", label: "Exam vs heuristic, 20 decks", fmt: v => pct(v), desc:
      "Stage 5's score against the rule-based bot: every pairing of the 20 decks once a side. Passes when the last 3 exams average the dashed line and each deck reaches its own mark in one."},
    {key: "exam4", exam: "heuristic", decks: "archetypes:Hog 2.6 Cycle|Classic Log Bait|Golem Beatdown|X-Bow 3.0|LavaLoon",
     n: 8, starts: "4", label: "Exam vs heuristic, 8 decks", fmt: v => pct(v), desc:
      "Stage 4's score: 384 battles against the rule-based bot, every pairing of the 8 decks. It passes when the last 3 exams average the pass mark (dashed line) and each deck reached its own mark in one of them."},
    {key: "exam3", exam: "frozen", vs: "stage2", decks: "archetypes", starts: "3", label: "Exam vs its stage 2 self", fmt: v => pct(v), desc:
      "Stage 3's score: 192 battles against itself as it was when it passed stage 2 (frozen), each side with one of the 4 archetypes. Marks allow for the matchup, and it must still beat the rule-based bot often enough."},
    // (user 2026-12-03: its own graph under the exam's, All decks only)
    {key: "decks_reached", reached: true, optional: true, label: "Decks at their mark", fmt: v => v.toFixed(0), desc:
      "At each exam: how many decks reached their own mark (the dashed line on each deck's exam graph) in one of the stage's last 3 exams. The stage needs all of them (dashed line). Measured against today's marks."},
    {key: "vs_bot", optional: true, starts: "3", only: ["3", "6", "7", "8"], line: 0.75, label: "Bot check", avg: 1, fmt: v => pct(v), desc:
      "Self-play stages: its training wins against the rule-based bot ({share:heuristic} of the battles now), pairings counted equally as in the exam. The stage passes only while this is at the dashed line."},
    {key: "rf_yard", yard: "score", optional: true, label: "Score vs full-strength RoyaleFish", fmt: v => pct(v), desc:
      "A yardstick from outside the run: a snapshot plays RoyaleFish with nothing held back, every pairing of " +
      "the decks RoyaleFish knows once a side. Exams against its own frozen copy can rise without this rising."},
    {key: "exam_random", until: "0.5", exam: "random", decks: "mirror:Hog 2.6 Cycle", exact: true, label: "Exam vs random bot", fmt: v => pct(v), desc:
      "Stage 0.5's score: 200 battles against the random bot (a random card now and then, otherwise it waits). Passing it moved training on to stage 1."},
    {key: "exam", until: "1", exam: "heuristic", decks: "mirror:Hog 2.6 Cycle", exact: true, starts: "1", label: "Exam vs heuristic, Hog mirror", fmt: v => pct(v), desc:
      "Stage 1's score: each saved AI plays the same 200 battles against the rule-based bot, both with Hog 2.6 " +
      "Cycle, choosing its moves as it does in training, so scores compare fairly. At 95% training moves on to stage 2."},
    // (the wins: the right-hand column, col: 2; the exams and the reward on the left - the reward
    // under the exam's own graphs, user 2026-12-04)
    {key: "win_vs_random", col: 2, until: "0.5", label: "Wins vs random bot", avg: 20, fmt: v => pct(v), desc:
      "Training battles against the random bot (stage 0.5): only a few per update and different " +
      "every time, so noisier than the exam."},
    {key: "win_vs_heuristic", col: 2, optional: true, starts: "1", label: "Wins vs heuristic", avg: 20, fmt: v => pct(v), desc:
      "Training battles against the rule-based bot (stage 1): only a few per update and different " +
      "every time, so noisier than the exam."},
    {key: "win_vs_frozen", col: 2, starts: "3", only: ["3", "6", "7", "8", "run5:1"], label: "Wins vs its frozen self",
     stageLabel: {"run5:1": "Wins vs the human-taught AI"}, avg: 20, fmt: v => pct(v), desc:
      "Training battles against its frozen earlier self (stage 3: snapshot {snap3}; stage 6: {snap6}; stage 7: {snap7}; stage 8: {snap8}; run5: the human-taught AI it started from), {share:stage} of the " +
      "battles now: few per update, so noisier than the exam."},
    {key: "win_vs_snapshot", col: 2, label: "Wins vs old selves", avg: 20, fmt: v => pct(v), desc:
      "Battles against earlier saved versions of itself. Above 50% means it beats its past self, " +
      "so it is still improving."},
    {key: "win_vs_self", col: 2, label: "Wins vs itself", avg: 20, fmt: v => pct(v), desc:
      "Battles against itself as it is now: near 50% with all decks (run3 a bit under, as its weakest decks played more often). With a deck picked: that deck's wins between equal players."},
    {key: "win_vs_royalefish", col: 2, optional: true, rfBand: true, sub: true, label: "Wins vs RoyaleFish, held back", avg: 20, fmt: v => pct(v), desc:
      "Whole training battles against RoyaleFish, which waits out a share of its plays (under the graph) to keep " +
      "these battles close. The progress: that share falling."},
    {key: "ep_return", label: "Reward per battle", avg: 20, fmt: v => sgn(v, 2), desc:
      "Its average result: +1 a win, −1 a loss, −0.5 a draw. This is all it is trained on."},
  ], "How well it plays: the stage's exam (each saved snapshot plays a fixed set of battles beside " +
     "training), the checks a stage pass needs, and its wins in training against each kind of opponent."],
  ["Learning", [
    {key: "ent_choice", label: "Choice entropy", avg: 10, fmt: v => v.toFixed(2), desc:
      "How spread out its choices are between waiting and each card (0 = always the same). With a floor (dashed line) training pushes it up below it, so it can't lock into one habit. Falling slowly is normal."},
    {key: "entropy", col: 2, label: "Entropy (all moves)", avg: 10, fmt: v => v.toFixed(2), desc:
      "The same over every possible move, tiles included (0 = always the same move, up to ~7.7). Not " +
      "rewarded any more: rewarding this one made run2 spam cheap cards on scattered tiles."},
    // (run5's hold to the human copy: rl/learn.py)
    {key: "hold_far", optional: true, sub: true, goalKey: "hold_target", lineName: "Allowed", label: "Distance from human play", avg: 10, fmt: v => v.toFixed(3), desc:
      "How far its choices have moved from the human-taught AI it started from (0 = the same): the furthest of its three parts, under the graph. Past the dashed line the pull back grows, well under it the pull eases."},
    {key: "calm_one_tile", col: 2, optional: true, label: "Empty-board troops on one tile", avg: 20, fmt: v => pct(v), desc:
      "On an empty board (mostly a battle's first play), how much of a troop card's placement goes to its likeliest tile: 100% = always one tile. Measured only; the push is on the next graph. Snapshot checks: 82% beside the King Tower at 11550, 92% at 14350."},
    {key: "cards_low", col: 2, optional: true, label: "Cards under the floor", avg: 10, fmt: v => v.toFixed(1), desc:
      "How many of its cards it plays less often than the card floor. Those are pushed back up so it keeps trying them; above it, wins alone decide. Falling toward 0 is good."},
    {key: "calm_shared_tile", optional: true, line: 0.5, lineName: "Pushed down above", label: "Empty-board troops on the busiest tile", avg: 20, fmt: v => pct(v), desc:
      "On an empty board, the share of all troop placement on the single busiest tile. With a dashed line, training pushes that tile down above it (the tile only, not whether or what to play); each card can keep its own spot."},
    // (lane defense, both lanes pooled - user 2026-12-14: the network is exactly left-right symmetric
    // from 28048, so "Plays on its left lane" sat at 50% by design and the left/right defense graphs
    // matched; they were 95% left / 53% right before, from its old left-lane habit)
    {key: "lane_answer", parts: "lane_answer", col: 2, optional: true, label: "Answers a push in its lane", avg: 20,
      fmt: v => pct(v), desc:
      "While enemy troops are on its half: the share of its troop and building plays that go to the lane the " +
      "push comes down. Middle columns left out. Both lanes ~80% since 28048."},
    // (--aux-damage, 2026-12-07: off until asked for - the graph shows once the run logs it)
    // (the win prediction measured the damage prediction's way - user 2026-12-09: both alike)
    {key: "win_r2", optional: true, label: "Win prediction", avg: 10, fmt: v => pct(v), desc:
      "How well it guesses who will win from here: the share of the ups and downs of the result it learns " +
      "toward that its guess explains (0%: no better than always guessing the average). The same measure as " +
      "the damage-taken prediction's."},
    {key: "aux_dmg_r2", optional: true, label: "Damage-taken prediction", avg: 10, fmt: v => pct(v), desc:
      "Beside who will win, it guesses how much of its towers' health it loses in the next 30 s. The share of " +
      "that it explains (0%: no better than always guessing the average). Higher: it sees counter-pushes coming."},
    // (--aux-dealt, 2026-12-19: the damage-taken guess's pair)
    {key: "aux_dealt_r2", optional: true, label: "Damage-dealt prediction", avg: 10, fmt: v => pct(v), desc:
      "The same guess for the opponent's towers: how much of their health it takes in the next 30 s, and the " +
      "share of that it explains. Higher: it tells pushes that will land from ones that will be stopped."},
    // (--aux-next, built 2026-12-11: off until turned on - the graphs show once the run logs them)
    {key: "aux_next_acc", optional: true, label: "Opponent's next card guessed", avg: 10, fmt: v => pct(v), desc:
      "How often it guesses right which card the opponent plays in the next 5 s, or none. " +
      "Beating always guessing 'no card': it reads the opponent's cycle."},
    // (--aux-where / --aux-when, from ~27420: the same guess's where and when, each beside always guessing
    // the commonest answer - in the tooltip)
    {key: "aux_where_acc", optional: true, label: "— where it plays next", avg: 10, fmt: v => pct(v), desc:
      "How often it guesses right where the opponent's next play lands (a card, or a champion's ability: " +
      "where it stands): which lane, and their back, their side of the bridge or across. Plays within 10 s."},
    {key: "aux_when_acc", optional: true, label: "— when it plays next", avg: 10, fmt: v => pct(v), desc:
      "How often it guesses right how soon the opponent plays next, a card or a champion's ability: under 1 s, " +
      "1-2, 2-5, 5-10 or over 10 s."},
    // (the unit layer's graph - attn_moved - is in "Layers"; attn_top, the share of decisions
    // whose top move it changes, tracks it within a point and is logged only)
    // (the two as shares, user 2026-12-09; the KL and policy loss graphs go once these are logged)
    // (no line under it: the Gradient size graph folded in 2026-12-11, then its push shares dropped too, user
    // "i dont think i will really need to know that info")
    {key: "move_change", optional: true, label: "Update size", avg: 10, fmt: v => pct(v), desc:
      "How much one update changed its behavior: how far each move's chance moved on average (10%: " +
      "40% became 36% or 44%). Small on purpose; near 0: it stopped learning."},
    {key: "kl0", gone: "move_change", label: "Update size (KL)", avg: 10, fmt: v => v.toFixed(4), desc:
      "How much one update changed its behavior. Kept small on purpose so it can't throw away what it learned. Near 0 would mean it has stopped learning."},
    {key: "clip0", col: 2, label: "Clipped share", avg: 10, fmt: v => pct(v), desc:
      "Share of decisions where the update hit PPO's step limit. Up to ~20% is normal; much more means the steps are too big."},
    {key: "pg_right", col: 2, optional: true, label: "Moves pushed the right way", avg: 10, fmt: v => pct(v), desc:
      "Of the push each update gives (moves that went better than expected made more likely, worse ones " +
      "less), the share that moved the chances the right way, each move counted by how much better or " +
      "worse it went. 50%: no better than chance."},
    {key: "pg", gone: "pg_right", label: "Policy loss", avg: 10, fmt: v => sgn(v, 4), desc:
      "What each update steers by: moves that went better than expected become more likely, worse ones less. It hovers around 0 and isn't a score; only a huge value would mean trouble."},
    // (the change-between-snapshots graphs went with the teachers, user 2026-12-13)
  ], "How each learning step goes: how varied its choices are, how far an update moves them, how well it " +
     "predicts who wins, and the pushes that keep it from locking into one habit."],
  ["Layers", [
    {key: "use_board", optional: true, label: "Board picture", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the board picture: where every unit, building and tower is, as a grid of tiles. Measured by hiding it and seeing how far its move odds shift."},
    {key: "use_units", optional: true, label: "Unit list", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the unit list: each unit's details (target, attack timing, movement, spells in flight). The board shows where units are, so this is what only the list adds."},
    {key: "attn_moved", optional: true, label: "— unit relations", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the unit relation layer, the part of the unit list that relates units to each other " +
      "(which troop is attacking which). Part of the unit list above, not on top of it."},
    {key: "use_unit_tiles", optional: true, label: "\u2014 units on tiles", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the units on tiles: each unit's details put on the tile it stands on, so the tile picker sees what is where. Part of the unit list."},
    {key: "use_effects", optional: true, label: "\u2014 effects on units", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the effects on units: frozen, stunned, slowed, raged, poisoned, shields, charges and dashes, an Inferno's ramp-up, time to deploy, damage already flying at it. Part of the unit list."},
    {key: "use_timers", optional: true, label: "— unit timers", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the units' timers and counters: cooldowns, evolution counters, a king waking, the Royal Chef's bar, unit levels. Near 0% until decks have champions, evolutions, heroes or tower troops. Part of the unit list."},
    {key: "use_unit_stats", optional: true, label: "— unit numbers", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the game's numbers for each unit on the board: hitpoints, damage, hit speed, range, speed, targets, death effects. Starts at 0% and grows as it learns. Part of the unit list."},
    {key: "use_shots", optional: true, label: "Shots in flight", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without shots that land where aimed (Mortar shells, Bowler rocks, Magic Archer arrows): where each is, where and when it lands. Starts at 0%; grows only if training finds a use."},
    {key: "use_tower_troops", optional: true, label: "Tower troops", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without each side's tower troop (Cannoneer, Dagger Duchess, Royal Chef). 0% while every deck plays the Tower Princess."},
    {key: "use_evo", optional: true, label: "Evos and heroes", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without what it knows of evos and heroes: each card's evo cycle and slot, the opponent's once their diamond shows, hero slots, and which past plays came out evolved or as heroes. Starts near 0% and grows as it learns them."},
    {key: "use_card_levels", optional: true, label: "Card levels", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without each card's level against the others in the battle. 0% while every card is at tournament level."},
    {key: "use_tilepos", optional: true, label: "Tile positions", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the tiles' own features, which let it tell tiles apart on empty ground (\"two rows " +
      "before the river\"): they only change where it places a card."},
    {key: "use_kind_pickers", optional: true, label: "Tile pickers by kind", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change if troops, buildings and spells share one tile picker instead of their own: how far the three have learnt apart."},
    {key: "use_card_tile", optional: true, label: "Cards' own tile maps", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without each card's own tile map: a tile preference per card that only that card's battles train, so one card's lessons don't move the others."},
    {key: "use_opp_cards", col: 2, optional: true, label: "Opponent's cards seen", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the cards the opponent has played: their last four plays (the next one back in their " +
      "hand) and the others seen, so which are in their hand now."},
    {key: "use_cycle", col: 2, optional: true, label: "Its own card cycle", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without its own cycle: the cards it played last, which come back to its hand after the next " +
      "one. Its own hand isn't hidden: it needs that to play."},
    {key: "use_own_deck", optional: true, label: "Its own deck", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without knowing its whole deck (all 8 cards, not their order) from the start of the battle. Starts at 0% and grows as it learns to use it."},
    {key: "use_card_stats", col: 2, optional: true, label: "Card numbers", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the game's numbers for each card (cost, its units and their numbers, a spell's damage and radius), wherever a card appears. Starts at 0% and grows as it learns to use them."},
    {key: "use_history", col: 2, optional: true, label: "Play history", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the play history: both sides' plays (card, whose, where, how long ago). The last 32 until its purple line, the whole battle (up to 96) since. Includes the older plays row below."},
    {key: "use_old_plays", col: 2, optional: true, label: "— older plays", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without plays older than the newest 32 (the opening, pushes long ago). Part of the play history, read by its own layer. Starts at 0% and grows as it learns to use them."},
    {key: "use_core", col: 2, optional: true, label: "Attention core", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without the attention core: layers where the decision, every unit, every card and the newest plays all look at each other. Starts at 0% and grows as it learns to use it."},
    {key: "use_numbers", col: 2, optional: true, label: "All the numbers", avg: 20, fmt: v => pct(v), desc:
      "How much its choices change without every number at once: the five groups below, and how many units each side has."},
    {key: "use_towers", col: 2, optional: true, label: "— tower HP and crowns", avg: 20, fmt: v => pct(v), desc:
      "Part of the numbers: the crowns, each tower's HP and how much of each side's towers stands."},
    {key: "use_clock", col: 2, optional: true, label: "— clock and overtime", avg: 20, fmt: v => pct(v), desc:
      "Part of the numbers: how far into the battle it is, whether it is overtime, and whether plays are allowed yet."},
    {key: "use_hand_costs", col: 2, optional: true, label: "— hand costs and ready cards", avg: 20, fmt: v => pct(v), desc:
      "Part of the numbers: what each card in its hand costs, which it can play now, and the next card's cost."},
    {key: "use_opp_elixir", col: 2, optional: true, label: "— opponent's counted elixir", avg: 20, fmt: v => pct(v), desc:
      "Part of the numbers: the opponent's elixir as a player who counts their plays would know it, and how " +
      "many of their cards it has seen."},
    {key: "use_elixir", col: 2, optional: true, label: "— its own elixir", avg: 20, fmt: v => pct(v), desc:
      "Part of the numbers: its own elixir. Low because the list of legal moves already rules out cards it " +
      "can't afford."},
  ], "How much its choices depend on each part of what it sees: the share of its move odds that moves when that part is hidden. Parts overlap, so they don't add up to 100%. A row starting with — is part of the row above it. Measured from ~9790."],
  ["Battles", [
    {key: "ep_s", label: "Battle length", avg: 20, fmt: v => mmss(v * 20), desc:
      "Game time per battle. Regulation is 3:00; level battles go to overtime, up to 5:00."},
    {key: "plays", label: "Cards per battle", avg: 20, fmt: v => v.toFixed(1), desc:
      "Cards the learning AI plays in a battle."},
    // (user 2026-12-12; stage 8 brought the champions)
    {key: "ability_presses", optional: true, sub: true, label: "Ability presses per battle", avg: 20, fmt: v => v.toFixed(2), desc:
      "In its battles with a champion in its deck: how often it pressed the champion's ability button."},
    {key: "waits", optional: true, label: "Waits per battle", avg: 20, fmt: v => v.toFixed(1), desc:
      "How often a battle it chose a normal wait: keep its elixir and decide again within 2 s, or sooner if something happens. Run5 leaves out moments where waiting was all it could do."},
    // (the save-ups for a champion's or hero's ability are counted here too: a move of their own from
    // 2026-12-20, with no graph or line of their own - user, the same day)
    {key: "saves", optional: true, onlyIfAny: true, label: "Save-ups per battle", avg: 20, fmt: v => v.toFixed(1), desc:
      "How often a battle it chose to save up: for a card it can't pay for yet, to 9 elixir for a push, or for a champion's or hero's ability. While saving only threats wake it, so saving for a Golem is one decision."},
    {key: "refused", onlyIfAny: true, label: "Refused plays", sum: true, fmt: v => v.toFixed(0), bad: v => v > 0, desc:
      "Plays the game rejected, all run. Must stay 0: anything else means the AI was offered a " +
      "move the game doesn't allow. Hidden again 50 updates after the last one."},
    {key: "crashed", onlyIfAny: true, label: "Crashed battles", sum: true, fmt: v => v.toFixed(0), bad: v => v > 5, desc:
      "Battles whose engine died or lost its connection (a network drop resets the link to WSL), all run. " +
      "They are dropped (not counted as a win or loss). Hidden again 50 updates after the last one."},
  ], "What its training battles look like: how long they last and how many cards, waits and save-ups it " +
     "makes in one, plus two health checks that must stay at 0."],
  ["Win conditions", [
    {key: "golem_back", optional: true, card: "Golem", label: "Golems placed at the back", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Golem at the back, how often it did: it walks slowly while support builds behind it (behind the King Tower and right beside it). About 4% at random; 26% before the xbow-reach line, when it was the 5 back rows."},
    {key: "golem_bridge", optional: true, card: "Golem", label: "Golems placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "The same for the bridge (its 3 columns, 3 rows deep): a Golem there reaches a tower sooner, with less support. " +
      "Only measured: ~8% at random (22% before the xbow-reach line, when whole rows counted)."},
    {key: "hog_bridge", optional: true, card: "HogRider", label: "Hog Riders placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Hog Rider, how often it went to the 3 rows before the river (any column: it jumps the river), where it crosses at once. About 22% at random."},
    {key: "xbow_with_own", counts: true, optional: true, card: "Xbow", label: "X-Bows played with one of its own standing", avg: 20, fmt: v => pct(v), desc:
      "Of the X-Bows it played, how many while one of its own still stood. Only measured."},
    {key: "xbow_in_front", counts: true, optional: true, card: "Xbow", label: "X-Bows placed in front of their own", avg: 20, fmt: v => pct(v), desc:
      "Of the X-Bows played while one of its own stood, how many went 1+ tile nearer the enemy than the standing one, within 3 tiles to its side: " +
      "stacking further forward. Only measured."},
    {key: "xbow_in_range", optional: true, card: "Xbow", label: "X-Bows aimed in range", avg: 20, fmt: v => pct(v), desc:
      "When it could play an X-Bow in reach of a standing enemy tower, how often it did. About 17% at random with all towers up. " +
      "Before the xbow-reach line the middle spots weren't counted, though they reach."},
    {key: "barrel_tower", optional: true, card: "GoblinBarrel", label: "Goblin Barrels on or by a tower", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Goblin Barrel, how often it went on or beside an enemy tower (2 tiles to its sides, 3 rows above and below; 2 for the King Tower). About 28% at random (24% before the tower-rows line)."},
    {key: "lava_corner", optional: true, card: "LavaHound", label: "Lava Hounds placed in a back corner", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Lava Hound in a back corner, how often it did: the 3x3 tiles in either back corner, the usual spot, " +
      "where it starts a slow push. About 8% at random."},
    {key: "lava_back", optional: true, card: "LavaHound", label: "Lava Hounds placed at the back", avg: 20, fmt: v => pct(v), desc:
      "The same for the back as the Golem's: the 6 tiles behind the King Tower and the 2 rows right beside it. Only measured: about 4% at random."},
    {key: "lava_bridge", optional: true, card: "LavaHound", label: "Lava Hounds placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "The same for the 3 rows before the river (any column: it flies): a Lava Hound there reaches a tower sooner, usually with less behind " +
      "it (or to tank for a push already on the board). Only measured: about 22% at random."},
    {key: "loon_bridge", optional: true, card: "Balloon", label: "Balloons placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Balloon, how much went to the 3 rows before the river (any column: it flies), where it reaches a " +
      "tower soonest. Only measured: ~22% at random."},
    {key: "miner_tower", optional: true, card: "Miner", label: "Miners sent beside a tower", avg: 20, fmt: v => pct(v), desc:
      "How often it played a Miner beside a standing enemy tower when it could (2 tiles to the sides, 3 rows above and below; 2 at the King Tower). Random: ~24% (19% before the tower-rows line). Defending Miners not counted."},
    {key: "wb_bridge", optional: true, card: "Wallbreakers", label: "Wall Breakers placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "When it could play Wall Breakers, how much of that choice went to the bridge (its 3 columns, 3 rows deep), where they " +
      "run straight at a tower. Only measured: about 8% at random."},
    {key: "ram_bridge", optional: true, card: "BattleRam", label: "Battle Rams placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Battle Ram, how much of that choice went to the bridge (its 3 columns, 3 rows deep): the usual " +
      "bridge-spam punish. Only measured: about 8% at random."},
    {key: "pekka_defend", optional: true, card: "Pekka", label: "P.E.K.K.As placed on an attacker", avg: 20, fmt: v => pct(v), desc:
      "Of the P.E.K.K.As it played, the share placed on an enemy troop on its own half: used to defend, as the deck intends."},
    {key: "pekka_calm", optional: true, card: "Pekka", label: "P.E.K.K.As played with nothing to defend", avg: 20, fmt: v => pct(v), desc:
      "Of the P.E.K.K.As it played, the share played with no enemy troop on its half: the start of a slow push rather than an answer."},
    {key: "mk_defend", optional: true, card: "MegaKnight", label: "Mega Knights placed on an attacker", avg: 20, fmt: v => pct(v), desc:
      "Of the Mega Knights it played, the share placed on an enemy troop on its own half: jumping onto a push to defend."},
    {key: "mk_calm", optional: true, card: "MegaKnight", label: "Mega Knights played with nothing to defend", avg: 20, fmt: v => pct(v), desc:
      "Of the Mega Knights it played, the share played with no enemy troop on its half: the start of a push rather than an answer."},
    {key: "musk3_defend", optional: true, card: "ThreeMusketeers", label: "Three Musketeers placed on an attacker", avg: 20, fmt: v => pct(v), desc:
      "Of the Three Musketeers it played, the share placed on an enemy troop on its own half: used to defend."},
    {key: "musk3_calm", optional: true, card: "ThreeMusketeers", label: "Three Musketeers played with nothing to defend", avg: 20, fmt: v => pct(v), desc:
      "Of the Three Musketeers it played, the share played with no enemy troop on its half: usually split at the back to build a push."},
    {key: "rg_bridge", optional: true, card: "RoyalGiant", label: "Royal Giants placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Royal Giant, how much of that choice went to the bridge (its 3 columns, 3 rows deep), from where " +
      "its range reaches a Princess Tower quickly. Only measured: about 8% at random."},
    {key: "gy_tower", optional: true, card: "Graveyard", label: "Graveyards on a tower", avg: 20, fmt: v => pct(v), desc:
      "When it could cast a Graveyard, how often it went on a standing enemy tower, where the skeletons land around it. About 15% at random."},
    {key: "mortar_with_own", counts: true, optional: true, card: "Mortar", label: "Mortars played with one of its own standing", avg: 20, fmt: v => pct(v), desc:
      "Of the Mortars it played, how many while one of its own still stood. Only measured."},
    {key: "mortar_in_front", counts: true, optional: true, card: "Mortar", label: "Mortars placed in front of their own", avg: 20, fmt: v => pct(v), desc:
      "Of the Mortars played while one of its own stood, how many went 1+ tile nearer the enemy than the standing one, within 3 tiles to its side: " +
      "stacking further forward. Only measured."},
    {key: "mortar_in_range", optional: true, card: "Mortar", label: "Mortars aimed in range", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Mortar in reach of a standing enemy tower, how often it did: the siege play. About 17% at random. " +
      "Before the xbow-reach line the middle spots weren't counted, though they reach."},
    {key: "giant_bridge", optional: true, card: "Giant", label: "Giants placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Giant, how much of that choice went to the bridge (its 3 columns, 3 rows deep) (a quick push; at " +
      "the back it walks while support builds up behind it). Only measured: about 8% at random."},
    {key: "ggiant_bridge", optional: true, card: "GoblinGiant", label: "Goblin Giants placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "The same for the Goblin Giant. Only measured: about 8% at random."},
    {key: "egiant_bridge", optional: true, card: "ElectroGiant", label: "Electro Giants placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "The same for the Electro Giant. Only measured: about 8% at random."},
    {key: "drill_tower", optional: true, card: "GoblinDrill", label: "Goblin Drills beside a tower", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Goblin Drill beside a standing enemy tower (the Miner's area), how much of that " +
      "choice went there. Only measured: about 24% at random (19% before the tower-rows line)."},
    {key: "egolem_bridge", optional: true, card: "ElixirGolem", label: "Elixir Golems placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "When it could play an Elixir Golem, how much of that choice went to the bridge (its 3 columns, 3 rows deep). Only " +
      "measured: about 8% at random."},
    {key: "hogs_bridge", optional: true, card: "RoyalHogs", label: "Royal Hogs placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "When it could play Royal Hogs, how much of that choice went to the 3 rows before the river (any column: they jump the river), where they cross " +
      "at once. Only measured: about 22% at random."},
    {key: "musk_back", optional: true, card: "ThreeMusketeers", label: "Three Musketeers placed at the back", avg: 20, fmt: v => pct(v), desc:
      "When it could play the Three Musketeers, how much of that choice went to the back (behind the King Tower and right " +
      "beside it): split there, the slow push. Only measured: about 4% at random."},
    {key: "skelbarrel_bridge", optional: true, card: "SkeletonBalloon", label: "Skeleton Barrels placed at the bridge", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Skeleton Barrel, how much of that choice went to the 3 rows before the river (any column: it flies), where it " +
      "reaches a tower soonest. Only measured: about 22% at random."},
  ], "Where it places each deck's win condition, by deck: pick a deck above to see its graphs (not shown with " +
     "All decks). A card two decks share (Hog Rider, Miner, Balloon, Battle Ram, Giant) has its own line in each. " +
     "Measured by deck from update ~11720; before that one number over every deck that had the card."],
  ["Buildings", [
    {key: "cannon_pull", optional: true, card: "Cannon", label: "Cannons placed to pull", avg: 20, fmt: v => pct(v), desc:
      "When it could play a Cannon, how often it went to the pulling spot in the middle of its half, where it drags a Hog Rider or Golem into both towers' range. About 10% at random."},
    {key: "cannon_answer", optional: true, card: "Cannon", label: "Cannons played as an answer", avg: 20, fmt: v => pct(v), desc:
      "Of the Cannons it played, how many with an enemy troop or building on its half (an answer), rather " +
      "than ahead of time. Only measured."},
    {key: "tesla_pull", optional: true, card: "Tesla", label: "Teslas placed to pull", avg: 20, fmt: v => pct(v), desc:
      "The same for the Tesla: how much of its chance of playing one went to the pulling spot. About 10% at random."},
    {key: "tesla_answer", optional: true, card: "Tesla", label: "Teslas played as an answer", avg: 20, fmt: v => pct(v), desc:
      "Of the Teslas it played, how many with an enemy troop or building on its half. Only measured."},
    {key: "inferno_pull", optional: true, card: "InfernoTower", label: "Inferno Towers placed to pull", avg: 20, fmt: v => pct(v), desc:
      "The same for the Inferno Tower (an answer to a Golem or a Hog Rider): how much of its chance of " +
      "playing one went to the pulling spot. About 10% at random."},
    {key: "inferno_answer", optional: true, card: "InfernoTower", label: "Inferno Towers played as an answer", avg: 20, fmt: v => pct(v), desc:
      "Of the Inferno Towers it played, how many with an enemy troop or building on its half. Only measured."},
    {key: "tombstone_pull", optional: true, card: "Tombstone", label: "Tombstones placed to pull", avg: 20, fmt: v => pct(v), desc:
      "The same for the Tombstone: how much of its chance of playing one went to the pulling spot, where it " +
      "and its skeletons draw a ground push off its lane. About 10% at random."},
    {key: "tombstone_answer", optional: true, card: "Tombstone", label: "Tombstones played as an answer", avg: 20, fmt: v => pct(v), desc:
      "Of the Tombstones it played, how many with an enemy troop or building on its half. Only measured."},
    {key: "bombtower_pull", optional: true, card: "BombTower", label: "Bomb Towers placed to pull", avg: 20, fmt: v => pct(v), desc:
      "The same for the Bomb Tower: how much of its chance of playing one went to the pulling spot. " +
      "About 10% at random."},
    {key: "bombtower_answer", optional: true, card: "BombTower", label: "Bomb Towers played as an answer", avg: 20, fmt: v => pct(v), desc:
      "Of the Bomb Towers it played, how many with an enemy troop or building on its half. Only measured."},
    {key: "cage_pull", optional: true, card: "GoblinCage", label: "Goblin Cages placed to pull", avg: 20, fmt: v => pct(v), desc:
      "How much of its chance of playing a Goblin Cage went to the pulling spot. About 10% at random."},
    {key: "cage_answer", optional: true, card: "GoblinCage", label: "Goblin Cages played as an answer", avg: 20, fmt: v => pct(v), desc:
      "Of the Goblin Cages it played, how many with an enemy troop or building on its half. Only measured."},
    {key: "collector_back", optional: true, card: "Elixir Collector", label: "Elixir Collectors placed at the back", avg: 20, fmt: v => pct(v), desc:
      "When it could play an Elixir Collector, how much of that choice went to the back: 1+ row behind the " +
      "Princess Towers' center, any column. Only measured. Before update 15800, only the Golem's back tiles."},
  ], "Where and when it plays its defensive buildings, by deck: pick a deck above to see its graphs (not shown " +
     "with All decks; the decks without one show none). Measured by deck from update ~11720."],
  ["Speed", [
    {key: "bph", label: "Battles per hour", avg: 20, fmt: v => Math.round(v).toLocaleString(), desc:
      "Finished battles per hour, over all the battles running at once."},
    {key: "sps", label: "Decisions per second", avg: 20, fmt: v => Math.round(v).toLocaleString(), desc:
      "Decisions it learns from per second. Run5 learns from both sides of its battles against itself, and leaves out moments with only one possible move."},
    {key: "update_s", label: "Update time", avg: 20, fmt: v => v.toFixed(1) + " s", desc:
      "Seconds the learner takes to learn from one batch (the battles keep running meanwhile)."},
    {key: "wait_s", optional: true, label: "Waiting for battles", avg: 20, fmt: v => v.toFixed(1) + " s", desc:
      "Seconds the learner waits, after an update, for the workers to finish the next batch of decisions. " +
      "Near 0: the learning step is what limits speed. Large: the battles are."},
    {key: "wt_moves", optional: true, label: "Battles waiting for their moves", avg: 20, fmt: v => pct(v), desc:
      "Of all the time the battle workers have, the share spent waiting for their moves to be picked on the " +
      "GPU (one place picks every battle's moves, the exam's too). The rest is the battles themselves."},
    {key: "half_moves", optional: true, line: 0.01, lineName: "Limit", label: "Half precision's effect on moves", avg: 1, fmt: v => (100 * v).toFixed(2) + "%", bad: v => v > 0.01, desc:
      "How much of its move chances shifts when moves are picked in half precision instead of full, checked every update on 256 positions. Past the limit, the next batch's moves are picked in full precision."},
  ], "How fast training runs, and which side limits it: the learning step (Update time) or the battles " +
     "(Waiting for battles, Battles waiting for their moves; both measured from update ~12470). The full time " +
     "breakdown is still in the log (learn_s, measure_s, srv_parts, worker_time)."],
]

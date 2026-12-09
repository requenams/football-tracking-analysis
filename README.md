# Football tracking analysis: pressure and man marking

A small project on the open tracking data from [Metrica Sports](https://github.com/metrica-sports/sample-data):
two full matches with the position of all 22 players and the ball 25 times per second, plus event data.

The goal was to go beyond event data and answer questions that need everyone's position, not only
what happens on the ball:

1. How much do players run, and how fast? (physical report)
2. How close is the nearest defender when a player passes, and does it matter? (pressure)
3. Does a team defend man to man or zonally? (man marking index)

The last question is the most interesting one for me, because some teams are known for an
aggressive man to man press across the whole pitch, and I wanted to see if that style can be measured
directly from tracking data.

## Results

### Pressure on the passer

For each open play pass (completed or intercepted) I measured the distance from the passer to the
nearest opponent at the moment of the pass.

![Pass completion by distance to the nearest defender](outputs/figures/completion_by_pressure.png)

* Completion drops steadily as the nearest defender gets closer: from about 90% with no one within
  8 m to 81% with a defender within 2 m. The intervals of neighbouring bands overlap, so with two
  matches only the overall trend is solid, not each step.
* Using 3 m as the threshold for pressure, between 34% and 39% of passes were made under pressure.
* All four teams were pressed more in the final third (42% to 50% of passes) than in their own third
  (25% to 41%), which is what you would expect from a defending block protecting its goal.

### Man marking index

For every moment a team is defending (sampled at 5 Hz, inside opponent possessions of at least 8
seconds), its outfield players are matched one to one with the opponent's outfield players by
minimising the total distance (Hungarian algorithm). Then two things are measured:

* **Pair stability:** how much of the possession each defender stays matched with the same opponent.
  A man marker keeps his man; a zonal defender hands runners over to a teammate.
* **Follow score:** when an attacker makes a run, does his usual defender copy it? This is the cosine
  similarity between the two velocity vectors, both taken relative to their own team's average
  movement, so the whole block sliding across the pitch does not count as "following".

![Man marking index for the four teams](outputs/figures/marking_index.png)

| Game | Defending team | Pair stability | Follow score | Control (random attacker) |
|---|---|---|---|---|
| 1 | home | 0.65 | 0.75 | -0.16 |
| 1 | away | 0.72 | 0.76 | -0.07 |
| 2 | home | **0.81** | **0.76** | -0.14 |
| 2 | away | 0.68 | 0.56 | -0.08 |

* The home team in game 2 is the most man oriented: its defenders stayed with the same opponent 81%
  of the time and copied his runs closely.
* The away team in game 2 is the most zonal on both measures, so the two metrics agree.
* As a check, the same follow score computed against a random opponent who is not the defender's man
  sits around zero (between -0.16 and -0.07), compared with 0.56 to 0.76 for the real pairs. So the
  score picks up real following and not just general movement.

The picture below shows one moment from a long possession against the most man oriented team. Each
dashed line links a defender with his matched opponent, and the tails show the last three seconds of
movement.

![Example of matched pairs during a possession](outputs/figures/marking_example.png)

### Physical report

`outputs/physical_report.csv` has distance, high speed running (above 19.8 km/h), sprints (above
25.2 km/h for at least one second) and top speed for every player. Outfield players who played the
whole match covered between 9.3 and 11.9 km, with top speeds between 26 and 32 km/h, which is in the
normal range for professional football and was a useful sanity check on the cleaning.

## Method notes

* **Cleaning.** Positions are converted to metres with the origin at the centre spot, and both halves
  are flipped so each team always attacks the same way. Speeds come from a Savitzky Golay filter on the
  frame to frame displacement, after removing jumps above 12 m/s as tracking errors. Top speed is the
  highest speed held for a full second, so single noisy frames do not count.
* **Possession** comes from the event data: it changes at passes, set pieces, recoveries and shots,
  and the time between the ball going out and the next set piece counts as dead ball.
* **Goalkeepers** are left out of the marking analysis.

## Limitations

* Two matches with anonymised teams, so the results describe these games, not a general rule.
  With more matches, the same code would give a much more reliable picture of each team.
* The matching gives every defender exactly one opponent, even when in reality he is guarding space.
  Pair stability alone can also be high for a zonal block if the opponent barely moves, which is why
  the follow score only uses frames where the attacker is actually running.
* The 3 m pressure threshold is a simple choice; the continuous distance is saved for every pass in
  `outputs/passes_with_pressure.csv` for anyone who wants a different definition.

## How to run

```bash
git clone --depth 1 https://github.com/metrica-sports/sample-data data/metrica
pip install -r requirements.txt
python run_all.py
```

Everything runs in about ten seconds and writes the tables to `outputs/` and the figures to
`outputs/figures/`.

## Structure

```
src/load.py        loading, cleaning, velocities and possession
src/physical.py    physical report per player
src/pressure.py    pressure on the passer
src/marking.py     man marking index
run_all.py         runs everything and saves tables and figures
```

## Next steps

* Add a pitch control model to see which spaces the pressing team leaves open.
* Use the third Metrica match (different format, loadable with [kloppy](https://kloppy.pysport.org/))
  and the SkillCorner open data to test the marking index on more teams.
* Split the marking index by zone, to see whether a team marks man to man only in the opponent's half.

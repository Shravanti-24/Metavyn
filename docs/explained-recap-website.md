# The Metavyn website, explained simply

It answers the three questions a district health officer would ask, in the order they would
ask them: **Where first? What do we need? Can I trust this?**

## What is on it

1. **Where to act.**
   - **Districts to watch:** up to five districts, ranked by how many more patients than usual
     are expected, each with its reason in one sentence.
   - **Kerala map:** the same answer as a picture. Click a district to see its numbers and its
     last two years. When most of the state is red, switch the colours to **Number of patients** to
     see where the biggest numbers are.
2. **Supplies planner.** Turns the patients into beds, test kits and drip fluid. Type in what
   you have and it shows what is missing. [Explained here](explained-supplies-planner.md).
3. **Track record.** One story in three parts, like a cricket scorecard. Pick a month and a
   place, or press Play, and all three parts move together:
   - what it predicted against what really happened,
   - the **scoreboard so far**, against two simple rivals,
   - the **decision diary so far**: whether the alarm rang, for which districts, and why.

   The alarm means "a person should look at this". Metavyn does not change itself afterwards: we
   tested that, and it made the next predictions slightly worse.
4. **How it works.**

The date and illness at the top apply to the first two. How the prediction is made is
[explained here](explained-30-day-prediction.md).

## What came off the page on 2 January 2027

- **The old replay** ("Past outbreaks, replayed"). Its predictions came from the earlier engine.
  Its Play button, scoreboard and diary live on in the Track record.
- **The comparison with a "never-repaired" model.** The new engine doesn't repair itself, so there
  is nothing to compare. The repair work stays in the project, described in
  [the repair test](explained-repair-test.md).

## What the map colours mean

"Usual" is the middle value of the same dates over the last five years.

| Colour | Meaning |
| --- | --- |
| Red, far above usual | at least twice the usual, and at least 10 more patients |
| Orange, above usual | at least a quarter more than usual, and at least 10 more patients |
| Grey, about usual | anything in between |
| Blue, below usual | at least a fifth fewer than usual, and at least 10 fewer patients |

We chose these cut-offs ourselves. The "10 patients" rule stops a district from turning red
because it expects 3 patients instead of 1.

The map shows **predicted patients**. It is not a flood map, and the project still doesn't use
rainfall, disaster alerts or flood maps.

## Why the website doesn't do any thinking itself

Imagine a recorded cooking show versus a live one. A live show needs a kitchen,
gas and ingredients every time someone tunes in. A recording just plays.

The website is the recording. We run Metavyn once on our own computer, save
everything it did into small files (mainly `app/outlook.json`), and the
website only reads those files. That is why it can live on a **free** host and still load
quickly: it never needs a big computer.

## Where it lives, and what it costs

It runs on **Streamlit Community Cloud**, which hosts small websites for free as
long as the code is in a public GitHub repository (ours is). Cost: ₹0. If nobody
visits for a while it goes to sleep, and the first visitor after that waits about
a minute while it wakes up. **Open the link a few minutes before any
presentation.**

## How to update it

`app/outlook.json` holds everything that changes. Rebuild it
([how](explained-30-day-prediction.md)), look at the page on your own computer with
`streamlit run app/streamlit_app.py`, then push. The live site picks it up within a minute or two.
`experiments/build_map.py` made the map file and only needs running if the borders change.

Map borders: [DataMeet](https://github.com/datameet/maps), Census 2011, CC BY 2.5 India.

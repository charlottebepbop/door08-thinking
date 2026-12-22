# Video plan, about 2 minutes

Voiceover uses plain short sentences. Numbers come from results/results_table.md and results/paired.csv.

| Time | On screen | Voiceover |
|---|---|---|
| 0:00 to 0:15 | Title card: "Thinking on or off?" Then the Prior elves message from Door 8. | Elf Marzipan has a question. When is it worth switching TabPFN-4 Thinking on? I ran a test to find out. |
| 0:15 to 0:40 | README section "What it does" with the dataset list. Terminal showing ./run.sh start. | I used three public datasets of different types. Each ran with Thinking off and on, on 3 identical splits. For every run I recorded the score and what it cost. |
| 0:40 to 1:10 | Right half of results/pareto.png (runtime bars), then the results table runtime columns. | Thinking off takes 1.9 to 2.3 seconds per run. Thinking on takes 37 to 106 seconds. That is 17.5 to 46.3 times longer. |
| 1:10 to 1:30 | Left half of results/pareto.png. Point at the spread of the dots. | Now the gain. On the plot, a dot above zero means a lower error with Thinking. Across all splits, the change runs from -0.27 to +2.07 percent. |
| 1:30 to 1:45 | Results table, paired rows. Point at the splits improved column. | Credit-g improved on 2 of 3 splits. Bank marketing improved on 2 of 3. California housing improved on 3 of 3. Every mean gain was under one percent of the error. |
| 1:45 to 2:00 | Rule of thumb section of the README. End card with the repo link. | My rule of thumb: on small data, Thinking bought little for the time, and switch it on only when a held-out test on your data shows a gain. The docs expect bigger wins on large and time-ordered data. I did not test that, and it is the next step. |

Notes for recording:

- Do not show the TABPFN_TOKEN value or any terminal history that contains it.
- Say "relative error reduction" once, then use "gain".
- Keep the claim to what the table shows: 7 of 9 splits improved, mean relative gain under 1%, at 17.5x to 46.3x runtime.

# Homework 2 notes

The run below used `--fake`: a scripted judge and placeholder GPU tools.
Submit Q5-Q9 from the live normal run (`fixture_run` is false in metrics.json).
The fixture run does not count toward marginal cost.

## Question 1

Hybrid. The stages are fixed in code: plan, keyframe, judge, then video only after PASS.
The generator is the only step that chooses a tool, and code maps the judge scores to PASS, RETRY or WEAK.
That keeps a bad first keyframe from becoming a paid video.

## Question 2

Sana

## Question 3

Plain Python functions

## Question 4

Expected RETRY. Offline judge verdicts: [(1, 'RETRY'), (2, 'PASS')]

## Offline normal-run metrics (do not submit as the billed run)

- stop: done
- steps (model requests and tool calls): 8
- keyframe generations: 1
- marginal cost USD: 0.0
- cost by step: {}
- rejected share: 0.0

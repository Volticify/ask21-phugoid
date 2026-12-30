# Phugoid motion and loop boundaries of the ASK 21 glider

At what speed does a glider stop oscillating and start to loop, and how accurately can numerical methods find that speed?

This is a term project for MAT423E Numerical Solutions of Ordinary Differential Equations, Istanbul Technical University, December 2026. It uses the phugoid model with drag, with the values of the ASK 21 glider (trim speed 25 m/s, L/D = 34).

![Loop map: number of loops for each initial velocity](code/figures/exp9_loop_map.png)

*Loop map. Each point is an initial velocity, and the colour gives the number of loops. All boundaries lie on one spiral.*

## Main results

- Without drag the glider loops above 43.30 m/s. With drag the first boundary is 44.99 m/s.
- All loop boundaries lie on a single spiral. It is found by solving the equations backward in time from zero speed. The paper gives a proof.
- A second-order formula gives the first boundary with an error of about 1 mm/s.
- The polar form breaks down at zero speed because of the 1/v term. The Cartesian form does not.
- At the boundary the order of RK4 drops from 4 to about 3.
- Started from the formula, the secant shooting method finds a boundary in 6 or 7 flight computations. Bisection needs 37.
- When pitch motion is added, the model can keep looping. For two parameter sets there is numerical evidence of chaos. This is not a proof.

## Limits

The basic model has no stall, no load limit and no pilot. The results describe the model and are not flight advice. No published pitch data was found for the ASK 21, so that part uses data of the PW-5 glider.

## Contents

| Folder | Contents |
|---|---|
| [`code`](code) | Model, six ODE solvers written from scratch, Experiments 1 to 14, figures and 37 tests |
| [`docs/paper.pdf`](docs/paper.pdf) | Paper (45 pages) |
| [`docs/slides.pdf`](docs/slides.pdf) | Presentation (19 slides) |
| [`game/index.html`](game/index.html) | PHUGOID ACE, a browser game built on the loop map. [Play it here](https://volticify.github.io/ask21-phugoid/game/). |

The paper calls the code folder `3_Code`.

## Running the code

Python 3.11 or later is needed.

```bash
cd code
pip install -r requirements.txt
python experiments/run_all.py --verify
python -m pytest tests/ -v
```

[`code/README.md`](code/README.md) lists the other options.

## Use of AI

This project was prepared with extensive help from an AI assistant (Claude, Anthropic). The AI wrote the Python code and the tests, ran the experiments, produced the figures, worked out the derivations, searched the literature and checked the references, drafted the text, translated it into English and prepared the slides. The cover image of the presentation was made with Higgsfield. The author chose the topic and the direction of the study and takes responsibility for the final text.

## Sources and licence

The base equations follow Module 1 of [Practical Numerical Methods with Python](https://github.com/numerical-mooc/numerical-mooc), Copyright (c) Barbagroup, instructional material under [CC BY 3.0](http://creativecommons.org/licenses/by/3.0/). The glider values come from the manufacturer's brochure. The full reference list is in the paper.

The code and the game are under the [MIT License](LICENSE). The licence does not cover the paper and the slides in `docs`.

Author: Cem Eren Özgöncü

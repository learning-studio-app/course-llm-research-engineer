# LLM Research Engineer 2027

Course series for the Learning Studio plugin, suggested mount slug
`llm-research-engineer-2027` (course id `llm-research-engineer-2027-jax`, version
`1.0.0`).

This directory is one self-contained course. It holds content only: no learner
data, no executable hooks and no plugin code. Learning Studio mounts it
read-only as a Git submodule of the learner's private repository and keeps all
personal progress, gaps and lecture overlays outside it, so pulling a new
version of the course never touches a learner's history.

## Layout

```text
course.json            course index, phases and gap policy
concept_graph.json     prerequisite concept graph with bridges and check questions
areas.json             names of the subjects that concepts belong to
source_catalog.json    every paper, video and document the lectures cite, with its URL
lectures/              24 fully authored lectures (LNN.json), one file each
schemas/               JSON Schemas for the files above and for learner records
examples/              synthetic examples and gap-engine conformance vectors
media/                 small bundled animations and diagrams (lecture_NN/...)
labs/                  runnable JAX labs (starters, reference solutions, tests):
                       lecture_01 lecture_02 lecture_03 lecture_04 lecture_05 lecture_06 lecture_07 lecture_08 lecture_09 lecture_10 lecture_11 lecture_12 lecture_13 lecture_14 lecture_15 lecture_16 lecture_17 lecture_18 lecture_19 lecture_20 lecture_21 lecture_22 lecture_23 lecture_24
nanolm/                runnable integrated JAX language-model package & checkpoint tests
projects/              the homework projects: one LLM built up across the course
tools/                 course checker and catalog-entry generator
```

File references inside the course are relative to this directory, for example
`media/lecture_01/...` and `labs/lecture_01/exercises.py`.

An exercise is either `"starter_status": "bundled_runnable"` (its starter and
test files are in `labs/lecture_NN/` here) or `"starter_status": "guided_spec"`
(no files ship; the learner implements the listed functions in their own
workspace and checks the stated expected result themselves). Only the labs
listed above are runnable; every other exercise is a guided spec.

## Check

The checker comes from the
[course template](https://github.com/learning-studio-app/course-template), which
also has the authoring guide. CI runs the same commands on every pull request.

```shell
python -m pip install -r tools/requirements.txt
python tools/validate_course.py          # structure, references and sources
python tools/validate_course.py --labs   # also runs all 24 labs
```

`--labs` needs the packages in the labs' `requirements.txt` files.

## Publish

```shell
git init -b main
git add .
git commit -m "Course series llm-research-engineer-2027 1.0.0"
git remote add origin https://<your-git-host>/<owner>/llm-research-engineer-2027.git
git push -u origin main
```

Any ordinary Git host works. Publish every commit that learners may have
pinned; do not rewrite history.

## Use

In Learning Studio open **Settings > Repositories & Sync** (or click **Mount
from Git URL…** in **Explore**), enter the series slug `llm-research-engineer-2027` and the
repository's `https://` URL, and choose **Add course**. Learning Studio adds
it as a submodule under `courses/llm-research-engineer-2027`, validates it and switches to
it. **Update** later moves the pin to the newest commit.

## Edit

Keep ids stable (`L01`, `L01.S09`, `math.jacobian`, ...): learner overlays
refer to them. Change a lecture's `version` when its segments change. Text is
Markdown with Unicode math, without LaTeX or HTML. Media must stay small and
be referenced from a lecture's `media[]` list to be served.

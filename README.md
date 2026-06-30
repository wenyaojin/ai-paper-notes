# AI Paper Reading Notes

Structured reading notes for foundational and recent papers in language models, vision–language models, agents, and related areas. Maintained as part of an independent study program in modern AI / ML.

The notes are written in Chinese (primary language of study), with paper titles, technical terms, and key equations kept in English. Each note follows roughly the same template: motivation → core method → key results → strengths / weaknesses → connections to other work → personal questions.

---

## What's here

15 notes to date, organized by theme rather than by date.

### Foundations
- [Attention Is All You Need](./attention-is-all-you-need.md) — Transformer (Vaswani et al., 2017)
- [BERT](./bert.md) — Devlin et al., 2018
- [ViT](./vit.md) — Dosovitskiy et al., 2020
- [Scaling Laws](./scaling-laws.md) — Kaplan et al., 2020

### Large Language Models
- [GPT-3](./gpt-3.md) — Brown et al., 2020
- [InstructGPT / RLHF](./instructgpt.md) — Ouyang et al., 2022
- [LLaMA](./llama.md) — Touvron et al., 2023

### Multimodal
- [CLIP](./clip.md) — Radford et al., 2021
- [LLaVA](./llava.md) — Liu et al., 2023
- [DDPM](./ddpm.md) — Ho et al., 2020

### Reasoning & Agents
- [Chain-of-Thought](./chain-of-thought.md) — Wei et al., 2022
- [ReAct](./react.md) — Yao et al., 2022
- [Toolformer](./toolformer.md) — Schick et al., 2023

### Survey / Synthesis
- [Self-Evolving Agents — A Survey](./self-evolving-agents-survey.md) — personal survey, taxonomy of 6 sub-directions with representative work, open problems, and proposed evaluation challenges
- [Offline Review Handbook](./offline-review.md) — a 2-hour, no-network revision guide covering 12 core papers: global narrative map, per-paper key points, math cheatsheet, concept disambiguation, and self-test questions

---

## How the notes are written

For each paper I try to:

1. Read the paper end-to-end before taking any structured notes (no summarizing on first pass).
2. Reconstruct the paper's argument in my own words — what problem it solves, what the key technical move is, what evidence supports the claim.
3. Note **strengths, weaknesses, and open questions** explicitly, not just summarize.
4. Connect the paper to other work I have read — what it builds on, what it implicitly contradicts.
5. Write down at least one question I would want to explore further.

The survey note (Self-Evolving Agents) takes the opposite direction: instead of summarizing a single paper, it builds a taxonomy across the field, with representative works and open problems per branch.

---

## Why public

Mostly to keep myself honest. Writing for a hypothetical reader forces clearer thinking than writing for myself. If any of the notes are useful to other people studying the same material, that's a bonus.

Corrections, disagreements, and "you missed X" comments are very welcome — please open an issue.

---

## Status

- Active. New notes are added as I work through the reading list.
- Older notes (mostly the Foundations and LLM sections) are stable; reasoning / agent / multimodal notes are still being revised as I read more in the area.

---

## Author

Wenyao Jin — [github.com/wenyaojin](https://github.com/wenyaojin)

## License

Notes are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). You are free to share and adapt with attribution.

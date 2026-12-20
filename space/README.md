---
title: RegCite
emoji: 🚗
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Cited Q&A over US FMVSS 571.208 (occupant crash protection)
---

# RegCite

Citation-grounded question answering for U.S. FMVSS §571.208. Every answer cites the exact
paragraph it came from, and the app refuses when the retrieved text does not support an answer.

Not legal advice. Verify against the official regulation before any compliance decision.

Source code: https://github.com/PriyankaYerolkar/automotive-regulations-rag

This Space needs two secrets (Settings -> Variables and secrets): `OPENAI_API_KEY`
and `ANTHROPIC_API_KEY`.

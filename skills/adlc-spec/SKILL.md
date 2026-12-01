# adlc-spec

Turn the approved requirement into a spec a builder can sign off and an engineer can build.

1. Restate the goal in one sentence, in the user's vocabulary (use the glossary).
2. List the components touched, using names from the repo map.
3. Write acceptance criteria as Given / When / Then. Each one must be checkable by an automated
   test: name the observable outcome, never "works correctly" or "is fast".
4. List out-of-scope items and open questions explicitly.

Output a single JSON object `{"spec": {...}}` matching the output schema. No prose outside it.

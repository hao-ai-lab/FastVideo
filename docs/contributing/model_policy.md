# Which models we add

FastVideo is not a catalog of every video model. We support a small set of models
and make them much faster than their original code. Every model we add has to be
tested, reviewed and kept working through each refactor.

:::note
This is a proposal. It takes effect once both maintainers agree.
:::

## What we look for

A new model needs all of these:

1. **Open weights** under a license that lets people use them, and a reference
   implementation to compare against.
2. **A reason to be here.** FastVideo can make it clearly faster or smaller, train
   or distill it, or use it as the base for a fast model. Running it at the same
   speed as Diffusers is not enough.
3. **Something new.** It is not already covered by a model we support.
4. **An owner.** One person agrees to fix it when it breaks.
5. **A maintainer who wants it.** They say yes on the issue before work starts.

## What we usually turn down

- Fine-tunes and merges of a supported model. These should load without new code.
- Older models that a supported one has replaced.
- Ports nobody plans to use or maintain.
- Several new models in one PR.

## How to propose one

Open an issue with the weights, the license, the reference code, what FastVideo
would add, the hardware you can test on, and who will own it.

## What a model PR needs

- Each component and the full pipeline compared against the reference, with the
  numbers, hardware and commands.
- Speed and peak memory on named hardware, next to the reference.
- A regression test, a runnable example and a support matrix entry.

The [porting guide](coding_agents.md) covers the steps.

## When we remove a model

We may remove a model when a better supported one covers the same use, when it has
no owner and breaks, or when it holds back shared code. The changelog announces it
one release ahead and names the last version that includes it.

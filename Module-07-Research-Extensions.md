[[Module-07|← Back to Module 07]]

# Module 07 — Research Extensions

## Suggested extensions
- Compare at least two established approaches in this area and explain the assumptions behind each.

## Paper-reading template
For each selected paper, record:
- Research problem and motivation
- Prior limitations
- Main contribution
- Mathematical objective and assumptions
- Architecture or algorithm
- Experimental protocol and datasets
- Results and comparison baselines
- Limitations and reproducibility concerns
- Follow-up questions

## Research discipline
Do not describe an extension as part of the supplied lecture PDFs unless the source explicitly supports that claim. Distinguish published evidence, your own experiment and your interpretation.

## Initial research directions

A useful first research exercise is to choose one assumption in the module and test its effect under a controlled setting. Possible directions include comparing alternative formulations, measuring sensitivity to data or hyperparameters, studying computational cost, and examining failure cases. For **Feedforward Neural Networks and Backpropagation**, a sensible starting path is: Trace one example through a network and record every tensor shape. Derive gradients for a single neuron, extend to a multilayer network, and compare scalar and vectorized forms. Use finite differences to check implementation correctness. Record the research question, hypothesis, dataset or synthetic setup, baselines, metrics, results, limitations and reproducibility details. Do not present a proposed experiment as a completed result.

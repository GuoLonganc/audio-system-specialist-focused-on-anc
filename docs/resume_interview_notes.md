# Resume And Interview Notes

## Resume bullets template

- Built an ANC-oriented audio ML prototype that classified environmental sound scenes and mapped them to adaptive ANC operating profiles for TWS-like usage scenarios.
- Trained and evaluated a lightweight PyTorch acoustic scene classifier on short audio segments, using log-mel features and confusion-matrix analysis to study scene separability and profile-selection reliability.
- Framed the system under edge constraints including model size, inference latency, and product tradeoffs among attenuation strength, comfort, and environmental awareness.

## 30-second version

I built a lightweight audio ML prototype for adaptive ANC support. The model classifies short environmental audio clips into scene categories like transit, traffic, or quiet outdoor spaces, then maps those predictions to ANC profiles. I chose this formulation because it is more realistic for a TWS product than claiming a fully learned end-to-end ANC controller without device-specific acoustic path modeling.

## 2-minute version

The project goal was to explore how ML could support ANC in a product-realistic way. Instead of trying to directly generate anti-noise, I treated environment awareness as a front-end module. I used short environmental audio segments, extracted log-mel features, trained a lightweight classifier, and then mapped the predicted scene to a small set of ANC profiles such as transit, indoor public, urban outdoor, and quiet comfort.

That framing let me evaluate both ML performance and product tradeoffs. I looked at overall classification accuracy, confusion between scenes, and whether the model was small enough to discuss edge deployment. The most important takeaway was not just the top-line metric, but how scene errors would affect ANC behavior. For example, confusing bus and metro may be acceptable if they map to the same transit profile, while confusing quiet park with street traffic is more meaningful from a user-experience standpoint.

## Key talking points

- This project adds environment awareness rather than replacing classical ANC.
- The profile mapping is intentional because product decisions are often coarser than raw scene labels.
- TWS constraints matter: latency, model size, power, comfort, and false-trigger behavior.
- A good model is not only accurate, but operationally safe and predictable.

## Likely interview questions

### Why not end-to-end deep ANC?

Because that would require a much more realistic closed-loop setup, including acoustic path modeling and hardware-specific constraints. For an interview-ready prototype, front-end environment awareness is more credible and easier to validate.

### Why scene classification instead of direct profile prediction?

Scene classification is easier to debug and explain. It also gives interpretable intermediate outputs that are useful for product teams and offline analysis.

### What would you add next?

- noise level and spectral tilt
- wind or motion detection
- profile hysteresis to avoid rapid switching
- edge export and timing benchmarks

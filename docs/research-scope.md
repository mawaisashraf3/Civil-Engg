# Camera based lane perception research workflow

```mermaid
flowchart LR
  subgraph A[Acquisition]
    C[Road camera frames]
    L[Lane boundary annotations]
  end
  subgraph B[Computation]
    V[Visibility restoration]
    F[Frame level lane extraction]
    T[Sequence tracking]
  end
  subgraph D[Research outputs]
    P[Lane geometry and confidence]
    M[Accuracy latency and continuity]
  end
  C --> V --> F --> T --> P
  L --> M
  P --> M
```

The schematic shows the flow from camera imagery and lane annotations to estimated lane boundaries and evaluation. The tracking path applies to ordered sequences. Single-frame evaluation uses the frame-level lane output.

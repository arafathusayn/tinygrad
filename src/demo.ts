"use operator overloading";

import plt from "./pyplot";
import { Value } from "./tinygrad/engine";
import { MLP } from "./tinygrad/nn";
import type { Layout } from "plotly.js-dist-min";

// Set random seed for reproducibility
const seed = 1337;
Math.random = (() => {
  let x = seed;
  return () => {
    x = (x * 9301 + 49297) % 233280;
    return x / 233280;
  };
})();

// Generate make_moons dataset (sklearn.datasets.make_moons equivalent)
function makeMoons(
  nSamples: number,
  noise: number,
): { X: number[][]; y: number[] } {
  const samples = nSamples;
  const outerCirc = Math.floor(samples / 2);
  const innerCirc = samples - outerCirc;

  const X: number[][] = [];
  const y: number[] = [];

  // Outer circle (moon 1)
  for (let i = 0; i < outerCirc; i++) {
    const angle = (Math.PI * i) / outerCirc;
    const x = Math.cos(angle) + (Math.random() - 0.5) * noise;
    const yVal = Math.sin(angle) + (Math.random() - 0.5) * noise;
    X.push([x, yVal]);
    y.push(0);
  }

  // Inner circle (moon 2)
  for (let i = 0; i < innerCirc; i++) {
    const angle = (Math.PI * i) / innerCirc;
    const x = 1 - Math.cos(angle) + (Math.random() - 0.5) * noise;
    const yVal = 1 - Math.sin(angle) - 0.5 + (Math.random() - 0.5) * noise;
    X.push([x, yVal]);
    y.push(1);
  }

  return { X, y };
}

// Helper function to log to both console and page
function log(message: string) {
  console.log(message);
  const logContent = document.getElementById("log-content");
  if (logContent) {
    const line = document.createElement("div");
    line.textContent = message;
    line.style.marginBottom = "2px";
    logContent.appendChild(line);
    logContent.scrollTop = logContent.scrollHeight;
  }
}

// Update training UI
function updateTrainingUI(
  step: number,
  totalSteps: number,
  loss: number,
  accuracy: number,
  lr: number,
) {
  // Update progress bar
  const progressFill = document.getElementById("progress-fill");
  if (progressFill) {
    const percentage = (((step + 1) / totalSteps) * 100).toFixed(0);
    progressFill.style.width = percentage + "%";
    progressFill.textContent = percentage + "%";
  }

  // Update metrics
  const currentStep = document.getElementById("current-step");
  if (currentStep) currentStep.textContent = (step + 1).toString();

  const currentLoss = document.getElementById("current-loss");
  if (currentLoss) currentLoss.textContent = loss.toFixed(4);

  const currentAccuracy = document.getElementById("current-accuracy");
  if (currentAccuracy)
    currentAccuracy.textContent = (accuracy * 100).toFixed(1) + "%";

  const currentLr = document.getElementById("current-lr");
  if (currentLr) currentLr.textContent = lr.toFixed(4);
}

// Update loss chart
let lossHistory: number[] = [];
let accuracyHistory: number[] = [];
let chartInitialized = false;

// Training state
let isTraining = false;
let shouldStop = false;

// Training parameters
let learningRateMultiplier = 1.0;
let trainingSteps = 100;
let vizDelay = 10;

function updateLossChart() {
  import("plotly.js-dist-min").then((Plotly) => {
    const steps = Array.from({ length: lossHistory.length }, (_, i) => i);

    const lossTrace = {
      x: steps,
      y: lossHistory,
      mode: "lines" as const,
      type: "scatter" as const,
      name: "Loss",
      line: {
        color: "#ff6b6b",
        width: 3,
        shape: "spline" as const,
        smoothing: 1.3,
      },
      fill: "tozeroy" as const,
      fillcolor: "rgba(255, 107, 107, 0.1)",
      yaxis: "y1",
    };

    const accTrace = {
      x: steps,
      y: accuracyHistory.map((a) => a * 100),
      mode: "lines" as const,
      type: "scatter" as const,
      name: "Accuracy (%)",
      line: {
        color: "#51cf66",
        width: 3,
        shape: "spline" as const,
        smoothing: 1.3,
      },
      fill: "tozeroy" as const,
      fillcolor: "rgba(81, 207, 102, 0.1)",
      yaxis: "y2",
    };

    const layout = {
      paper_bgcolor: "#2a2a2a",
      plot_bgcolor: "#1a1a1a",
      font: {
        color: "#e0e0e0",
        family: "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
      },
      xaxis: {
        gridcolor: "#3a3a3a",
        gridwidth: 1,
        zeroline: false,
        title: {
          text: "Training Step",
          font: { size: 11, color: "#999" },
        },
        tickfont: { size: 10, color: "#999" },
      },
      yaxis: {
        gridcolor: "#3a3a3a",
        gridwidth: 1,
        zeroline: false,
        title: {
          text: "Loss",
          font: { size: 11, color: "#ff6b6b" },
        },
        tickfont: { size: 10, color: "#ff6b6b" },
      },
      yaxis2: {
        gridcolor: "#3a3a3a",
        title: {
          text: "Accuracy (%)",
          font: { size: 11, color: "#51cf66" },
        },
        tickfont: { size: 10, color: "#51cf66" },
        overlaying: "y",
        side: "right",
        range: [0, 105],
        zeroline: false,
      },
      showlegend: true,
      legend: {
        x: 0.02,
        y: 0.98,
        bgcolor: "rgba(42, 42, 42, 0.8)",
        bordercolor: "#4a4a4a",
        borderwidth: 1,
        font: { size: 10 },
      },
      margin: { t: 10, r: 60, b: 35, l: 60 },
      hovermode: "x unified" as const,
      hoverlabel: {
        bgcolor: "#1a1a1a",
        bordercolor: "#4fc3f7",
        font: { size: 11 },
      },
    };

    const config = {
      responsive: true,
      displayModeBar: false,
    };

    if (!chartInitialized) {
      // Initial plot
      Plotly.newPlot("loss-chart", [lossTrace, accTrace], layout as Partial<Layout>, config);
      chartInitialized = true;
    } else {
      // Progressive update - extend existing traces
      Plotly.react("loss-chart", [lossTrace, accTrace], layout as Partial<Layout>, config);
    }
  });
}

// Loss function
function createLossFunction(X: number[][], y: number[], model: MLP) {
  return (batchSize?: number): { totalLoss: Value; accuracy: number } => {
    let Xb: number[][], yb: number[];

    if (batchSize === undefined) {
      Xb = X;
      yb = y;
    } else {
      // Random batch sampling (inline DataLoader)
      const ri = Array.from({ length: X.length }, (_, i) => i)
        .sort(() => Math.random() - 0.5)
        .slice(0, batchSize);
      Xb = ri.map((i) => X[i]);
      yb = ri.map((i) => y[i]);
    }

    // Convert inputs to Values
    const inputs = Xb.map((xrow) => xrow.map((x) => new Value(x)));

    // Forward the model to get scores
    const scores = inputs.map((input) => {
      const result = model.call(input);
      return result instanceof Value ? result : result[0];
    });

    // SVM "max-margin" loss
    const losses = yb.map((yi, i) => {
      const scorei = scores[i];
      const loss = new Value(1).add(new Value(-yi).mul(scorei));
      return loss.relu();
    });

    let dataLoss = losses.reduce((sum, l) => sum.add(l));
    dataLoss = dataLoss.mul(1.0 / losses.length);

    // L2 regularization
    const alpha = 1e-4;
    const regLoss = model
      .parameters()
      .reduce((sum, p) => sum.add(p.mul(p)), new Value(0))
      .mul(alpha);
    const totalLoss = dataLoss.add(regLoss);

    // Calculate accuracy
    const accuracy =
      yb.reduce((acc, yi, i) => {
        return acc + (yi > 0 === scores[i].data > 0 ? 1 : 0);
      }, 0) / yb.length;

    return { totalLoss, accuracy };
  };
}

// Visualize decision boundary
function visualizeDecisionBoundary(X: number[][], y: number[], model: MLP) {
  const h = 0.25;
  const xMin = Math.min(...X.map((p) => p[0])) - 1;
  const xMax = Math.max(...X.map((p) => p[0])) + 1;
  const yMin = Math.min(...X.map((p) => p[1])) - 1;
  const yMax = Math.max(...X.map((p) => p[1])) + 1;

  const xRange = plt.arange(xMin, xMax, h);
  const yRange = plt.arange(yMin, yMax, h);
  const [xx, yy] = plt.meshgrid(xRange, yRange);

  // Create Xmesh from meshgrid
  const Xmesh: number[][] = [];
  for (let i = 0; i < xx.length; i++) {
    for (let j = 0; j < xx[i].length; j++) {
      Xmesh.push([xx[i][j], yy[i][j]]);
    }
  }

  const inputs = Xmesh.map((xrow) => xrow.map((x) => new Value(x)));
  const scores = inputs.map((input) => {
    const result = model.call(input);
    return result instanceof Value ? result : result[0];
  });

  const Z: number[][] = [];
  let idx = 0;
  for (let i = 0; i < xx.length; i++) {
    const row: number[] = [];
    for (let j = 0; j < xx[i].length; j++) {
      row.push(scores[idx].data > 0 ? 1 : 0);
      idx++;
    }
    Z.push(row);
  }

  plt.figure();
  plt.contourf(xx, yy, Z, { cmap: "Spectral", alpha: 0.8 });
  plt.scatter(
    X.map((p) => p[0]),
    X.map((p) => p[1]),
    { c: y, s: 40, cmap: "Spectral" },
  );
  plt.xlim(xMin, xMax);
  plt.ylim(yMin, yMax);
  plt.title("Decision Boundary");
  plt.show("decision-boundary-plot");
}

// Training loop
async function train(
  model: MLP,
  loss: ReturnType<typeof createLossFunction>,
  X: number[][],
  y: number[],
  steps = 100,
) {
  isTraining = true;
  shouldStop = false;

  // Update buttons
  const startBtn = document.getElementById(
    "start-training",
  ) as HTMLButtonElement;
  const stopBtn = document.getElementById("stop-training") as HTMLButtonElement;
  const resetBtn = document.getElementById(
    "reset-training",
  ) as HTMLButtonElement;
  if (startBtn) startBtn.disabled = true;
  if (stopBtn) stopBtn.disabled = false;
  if (resetBtn) resetBtn.disabled = true;

  log("\nTraining...\n");

  const trainingStatus = document.getElementById("training-status");
  if (trainingStatus) {
    trainingStatus.textContent = "TRAINING";
    trainingStatus.className = "status-training";
  }

  for (let k = 0; k < steps; k++) {
    if (shouldStop) {
      log("\nTraining stopped by user!");
      break;
    }

    // Forward
    const { totalLoss, accuracy } = loss();

    // Backward
    model.zeroGrad();
    totalLoss.backward();

    // Update (SGD) with user-controlled learning rate
    const learningRate = learningRateMultiplier * (1.0 - (0.9 * k) / steps);
    for (const p of model.parameters()) {
      p.data -= learningRate * p.grad;
    }

    // Update history
    lossHistory.push(totalLoss.data);
    accuracyHistory.push(accuracy);

    // Update UI every step
    updateTrainingUI(k, steps, totalLoss.data, accuracy, learningRate);

    // Update chart progressively every step
    updateLossChart();

    if (k % 1 === 0) {
      log(
        `step ${k} loss ${totalLoss.data.toFixed(6)}, accuracy ${(
          accuracy * 100
        ).toFixed(1)}%`,
      );
    }

    // Update decision boundary visualization every 10 steps
    if (k % 10 === 0 || k === steps - 1) {
      visualizeDecisionBoundary(X, y, model);
      await new Promise((resolve) => setTimeout(resolve, vizDelay * 2));
    } else {
      // Small delay to allow UI updates
      await new Promise((resolve) => setTimeout(resolve, vizDelay));
    }
  }

  if (!shouldStop) {
    log("\nTraining completed!");
  }

  // Update status to complete
  if (trainingStatus && !shouldStop) {
    trainingStatus.textContent = "COMPLETE";
    trainingStatus.className = "status-complete";
  } else if (trainingStatus && shouldStop) {
    trainingStatus.textContent = "STOPPED";
    trainingStatus.className = "status-complete";
  }

  visualizeDecisionBoundary(X, y, model);
  updateLossChart();

  isTraining = false;

  // Update buttons
  if (startBtn) startBtn.disabled = false;
  if (stopBtn) stopBtn.disabled = true;
  if (resetBtn) resetBtn.disabled = false;
}

// Main demo
export function runDemo() {
  // Generate dataset
  const { X, y: yRaw } = makeMoons(100, 0.1);
  const y = yRaw.map((val) => val * 2 - 1); // make y be -1 or 1

  log("Dataset generated with " + X.length + " samples");

  // Visualize in 2D (like matplotlib)
  plt.figure([5, 5]);
  plt.scatter(
    X.map((p) => p[0]),
    X.map((p) => p[1]),
    { c: y, s: 20, cmap: "jet" },
  );
  plt.title("Dataset (Make Moons)");
  plt.show("dataset-plot");

  // Initialize a model
  let model = new MLP(2, [16, 16, 1]); // 2-layer neural network
  log(model.toString());
  log("number of parameters: " + model.parameters().length);

  // Display model info
  const updateModelInfo = () => {
    const modelInfo = document.getElementById("model-info");
    if (modelInfo) {
      const layerInfo = model.layers
        .map((layer, i) => {
          const neurons = layer.neurons.length;
          const type = layer.neurons[0].nonlin ? "ReLU" : "Linear";
          return `  Layer ${i + 1}: ${neurons} ${type} neurons`;
        })
        .join("\n");

      modelInfo.textContent = `Architecture: MLP(2 → 16 → 16 → 1)\n${layerInfo}\n\nTotal parameters: ${
        model.parameters().length
      }`;
    }
  };

  updateModelInfo();

  // Create loss function
  let loss = createLossFunction(X, y, model);

  // Setup controls
  const learningRateSlider = document.getElementById(
    "learning-rate",
  ) as HTMLInputElement;
  const stepsSlider = document.getElementById(
    "training-steps",
  ) as HTMLInputElement;
  const delaySlider = document.getElementById("viz-delay") as HTMLInputElement;

  const lrDisplay = document.getElementById("lr-display");
  const stepsDisplay = document.getElementById("steps-display");
  const delayDisplay = document.getElementById("delay-display");

  if (learningRateSlider) {
    learningRateSlider.addEventListener("input", (e) => {
      learningRateMultiplier = parseFloat((e.target as HTMLInputElement).value);
      if (lrDisplay) lrDisplay.textContent = learningRateMultiplier.toFixed(3);
    });
  }

  if (stepsSlider) {
    stepsSlider.addEventListener("input", (e) => {
      trainingSteps = parseInt((e.target as HTMLInputElement).value);
      if (stepsDisplay) stepsDisplay.textContent = trainingSteps.toString();
    });
  }

  if (delaySlider) {
    delaySlider.addEventListener("input", (e) => {
      vizDelay = parseInt((e.target as HTMLInputElement).value);
      if (delayDisplay) delayDisplay.textContent = vizDelay.toString();
    });
  }

  // Setup buttons
  const startBtn = document.getElementById("start-training");
  const resetBtn = document.getElementById("reset-training");
  const stopBtn = document.getElementById("stop-training");

  if (startBtn) {
    startBtn.addEventListener("click", () => {
      if (!isTraining) {
        train(model, loss, X, y, trainingSteps);
      }
    });
  }

  if (stopBtn) {
    stopBtn.addEventListener("click", () => {
      shouldStop = true;
    });
  }

  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      // Reset everything
      model = new MLP(2, [16, 16, 1]);
      loss = createLossFunction(X, y, model);
      lossHistory = [];
      accuracyHistory = [];
      chartInitialized = false;

      // Clear log
      const logContent = document.getElementById("log-content");
      if (logContent) logContent.innerHTML = "";

      // Reset UI
      const progressFill = document.getElementById("progress-fill");
      if (progressFill) {
        progressFill.style.width = "0%";
        progressFill.textContent = "0%";
      }

      const currentStep = document.getElementById("current-step");
      if (currentStep) currentStep.textContent = "0";

      const currentLoss = document.getElementById("current-loss");
      if (currentLoss) currentLoss.textContent = "-";

      const currentAccuracy = document.getElementById("current-accuracy");
      if (currentAccuracy) currentAccuracy.textContent = "-";

      const currentLr = document.getElementById("current-lr");
      if (currentLr) currentLr.textContent = "-";

      const trainingStatus = document.getElementById("training-status");
      if (trainingStatus) {
        trainingStatus.textContent = "READY";
        trainingStatus.className = "status-training";
      }

      // Clear charts
      const lossChart = document.getElementById("loss-chart");
      if (lossChart) lossChart.innerHTML = "";

      updateModelInfo();
      log("Reset complete. Ready to train!");
    });
  }

  // Initial status
  const trainingStatus = document.getElementById("training-status");
  if (trainingStatus) {
    trainingStatus.textContent = "READY";
    trainingStatus.className = "status-training";
  }

  log("Ready to train! Adjust parameters and click 'Start Training'");
}

import Plotly from "plotly.js-dist-min";

interface Figure {
  data: any[];
  layout: any;
  divId: string;
}

let currentFigure: Figure | null = null;
let figureCounter = 0;

export const plt = {
  figure(figsize?: [number, number]) {
    const divId = `plot-${figureCounter++}`;
    currentFigure = {
      data: [],
      layout: {
        paper_bgcolor: '#2a2a2a',
        plot_bgcolor: '#1a1a1a',
        font: { color: '#e0e0e0', family: 'Inter, -apple-system, BlinkMacSystemFont, sans-serif' },
        xaxis: {
          gridcolor: '#3a3a3a',
          gridwidth: 1,
          zeroline: false,
          showline: true,
          linecolor: '#4a4a4a',
          linewidth: 1
        },
        yaxis: {
          gridcolor: '#3a3a3a',
          gridwidth: 1,
          zeroline: false,
          showline: true,
          linecolor: '#4a4a4a',
          linewidth: 1
        },
        showlegend: true,
        width: figsize ? figsize[0] * 100 : undefined,
        height: figsize ? figsize[1] * 100 : undefined,
        margin: { t: 40, r: 20, b: 40, l: 50 },
        hovermode: 'closest',
        hoverlabel: {
          bgcolor: '#1a1a1a',
          bordercolor: '#4fc3f7',
          font: { size: 11 }
        }
      },
      divId
    };
    return currentFigure;
  },

  scatter(x: number[], y: number[], options?: {
    c?: number[] | string;
    s?: number;
    cmap?: string;
    label?: string;
    marker?: string;
  }) {
    if (!currentFigure) this.figure();

    const colors = options?.c;
    let markerColor: any;

    if (Array.isArray(colors)) {
      // Color by class with modern vibrant colors
      markerColor = colors.map(c => c === -1 ? '#4fc3f7' : '#ff6b6b');
    } else if (typeof colors === 'string') {
      markerColor = colors;
    } else {
      markerColor = '#4fc3f7';
    }

    const trace = {
      x,
      y,
      mode: 'markers' as const,
      type: 'scatter' as const,
      name: options?.label,
      marker: {
        size: options?.s || 10,
        color: markerColor,
        line: {
          color: '#2a2a2a',
          width: 1
        },
        opacity: 0.9
      }
    };

    currentFigure!.data.push(trace);
  },

  contourf(
    xx: number[][],
    yy: number[][],
    Z: number[][],
    options?: { cmap?: string; alpha?: number }
  ) {
    if (!currentFigure) this.figure();

    // Extract x and y grids
    const xGrid = xx[0];
    const yGrid = yy.map(row => row[0]);

    const colorscale = options?.cmap === 'jet' || options?.cmap === 'Spectral'
      ? [[0, '#4fc3f7'], [1, '#ff6b6b']]
      : [[0, '#4fc3f7'], [1, '#ff6b6b']];

    const trace = {
      x: xGrid,
      y: yGrid,
      z: Z,
      type: 'contour' as const,
      colorscale,
      showscale: false,
      opacity: options?.alpha || 0.6,
      contours: {
        coloring: 'heatmap' as const
      },
      hoverinfo: 'skip' as const
    };

    currentFigure!.data.unshift(trace); // Add as background
  },

  xlim(min: number, max: number) {
    if (!currentFigure) return;
    currentFigure.layout.xaxis.range = [min, max];
  },

  ylim(min: number, max: number) {
    if (!currentFigure) return;
    currentFigure.layout.yaxis.range = [min, max];
  },

  xlabel(label: string) {
    if (!currentFigure) return;
    currentFigure.layout.xaxis.title = label;
  },

  ylabel(label: string) {
    if (!currentFigure) return;
    currentFigure.layout.yaxis.title = label;
  },

  title(title: string) {
    if (!currentFigure) return;
    currentFigure.layout.title = { text: title, font: { color: '#e0e0e0' } };
  },

  show(divId?: string) {
    if (!currentFigure) return;

    const targetDiv = divId || currentFigure.divId;

    // Create div if it doesn't exist
    let div = document.getElementById(targetDiv);
    if (!div) {
      div = document.createElement('div');
      div.id = targetDiv;
      document.body.appendChild(div);
    }

    Plotly.newPlot(targetDiv, currentFigure.data, currentFigure.layout, {
      responsive: true,
      displayModeBar: false
    });

    currentFigure = null;
  },

  // Utility to create meshgrid like numpy
  meshgrid(x: number[], y: number[]): [number[][], number[][]] {
    const xx: number[][] = [];
    const yy: number[][] = [];

    for (let i = 0; i < y.length; i++) {
      const rowX: number[] = [];
      const rowY: number[] = [];
      for (let j = 0; j < x.length; j++) {
        rowX.push(x[j]);
        rowY.push(y[i]);
      }
      xx.push(rowX);
      yy.push(rowY);
    }

    return [xx, yy];
  },

  // Utility to create arange like numpy
  arange(start: number, stop: number, step: number): number[] {
    const arr: number[] = [];
    for (let i = start; i < stop; i += step) {
      arr.push(i);
    }
    return arr;
  }
};

// For compatibility
export default plt;

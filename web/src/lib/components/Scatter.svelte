<script lang="ts">
  import { onMount } from "svelte";
  import { DIMMED_ALPHA, groupColour, MARK_ALPHA, readColours } from "../colouring";
  import { theme } from "../theme.svelte";
  let {
    coords,
    labels,
    colors = undefined,
    title,
    highlighted = null,
    large = false,
    fill = false,
    pointLabels = [],
    dimOthers = true,
    onhighlight,
  }: {
    coords: Float64Array;
    labels: number[];
    /** One colour per point; replaces the colours made from `labels`. */
    colors?: string[];
    title: string;
    pointLabels?: string[];
    large?: boolean;
    /** Fill the height of the container instead of a fixed height. */
    fill?: boolean;
    highlighted?: number | null;
    /**
     * Draw the other points faintly while one is hovered. Off while the plot already shows a
     * previous result (the canvas is then dimmed as a whole), so that the two do not stack.
     */
    dimOthers?: boolean;
    onhighlight?: (index: number | null) => void;
  } = $props();
  let canvas = $state<HTMLCanvasElement>();
  let width = $state(400);
  let height = $state(340);
  let points: { x: number; y: number }[] = [];

  $effect(() => {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // The page's colors for the current theme; the plot redraws when it changes.
    void theme.resolved;
    const palette = readColours();
    ctx.fillStyle = palette.background;
    ctx.fillRect(0, 0, width, height);
    let normalizer = 0;
    for (const value of coords)
      normalizer = Math.max(normalizer, Math.abs(value));
    normalizer ||= 1;
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (let i = 0; i < coords.length; i += 2) {
      minX = Math.min(minX, coords[i] / normalizer);
      maxX = Math.max(maxX, coords[i] / normalizer);
      minY = Math.min(minY, coords[i + 1] / normalizer);
      maxY = Math.max(maxY, coords[i + 1] / normalizer);
    }
    const spanX = maxX - minX,
      spanY = maxY - minY;
    const scale =
      spanX === 0 && spanY === 0
        ? 1
        : spanY === 0
          ? (width - 48) / spanX
          : spanX === 0
            ? (height - 48) / spanY
            : Math.min((width - 48) / spanX, (height - 48) / spanY);
    const midX = (minX + maxX) / 2,
      midY = (minY + maxY) / 2;
    points = [];
    for (let i = 0; i < coords.length / 2; i++) {
      const x = width / 2 + (coords[i * 2] / normalizer - midX) * scale;
      const y = height / 2 - (coords[i * 2 + 1] / normalizer - midY) * scale;
      points.push({ x, y });
      ctx.fillStyle = colors ? colors[i] : groupColour(labels[i], palette);
      ctx.globalAlpha = highlighted === null || highlighted === i || !dimOthers ? MARK_ALPHA : DIMMED_ALPHA;
      ctx.beginPath();
      ctx.arc(
        x,
        y,
        highlighted === i ? 6 : coords.length > 10000 ? 1.7 : 3.5,
        0,
        2 * Math.PI,
      );
      ctx.fill();
      if (highlighted === i) {
        ctx.strokeStyle = palette.highlight;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  });
  onMount(() => {
    if (!canvas) return;
    const observer = new ResizeObserver(([entry]) => {
      width = Math.max(1, entry.contentRect.width);
      height = Math.max(1, entry.contentRect.height);
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  });
  function hover(event: MouseEvent) {
    const rect = canvas!.getBoundingClientRect();
    const x = event.clientX - rect.left,
      y = event.clientY - rect.top;
    let nearest: number | null = null,
      best = 144;
    points.forEach((p, i) => {
      const d = (p.x - x) ** 2 + (p.y - y) ** 2;
      if (d < best) {
        best = d;
        nearest = i;
      }
    });
    onhighlight?.(nearest);
  }
</script>

<div class="scatter" class:fill>
  {#if highlighted !== null}<div class="tooltip" aria-hidden="true">
      {pointLabels[highlighted] ?? `Point ${highlighted + 1}`}
    </div>{/if}
  <canvas
    class:large={large && !fill}
    class:fill
    bind:this={canvas}
    aria-label={title}
    onmousemove={hover}
    onmouseleave={() => onhighlight?.(null)}
  ></canvas>
</div>

<style>
  .scatter {
    position: relative;
    min-width: 0;
  }
  .tooltip {
    position: absolute;
    left: 12px;
    top: 12px;
    max-width: calc(100% - 24px);
    overflow-wrap: anywhere;
    color: var(--plot-tooltip-text);
    background: var(--plot-tooltip-bg);
    border: 1px solid var(--plot-tooltip-line);
    border-radius: 5px;
    padding: 5px 10px;
    font-size: 12px;
    pointer-events: none;
    z-index: 1;
  }
  canvas {
    display: block;
    width: 100%;
    height: 360px;
    border-radius: 0 0 10px 10px;
  }
  canvas.large {
    height: 560px;
  }
  .scatter.fill {
    position: relative;
    flex: 1 1 0;
    min-height: 200px;
  }
  canvas.fill {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    border-radius: 0;
  }
  @media (max-width: 640px) {
    canvas.large {
      height: 430px;
    }
  }
</style>

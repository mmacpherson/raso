<script lang="ts">
  import { onMount } from "svelte";
  let { coords, labels, title, highlighted = null, onhighlight }: {
    coords: Float64Array; labels: number[]; title: string;
    highlighted?: number | null; onhighlight?: (index: number | null) => void;
  } = $props();
  let canvas = $state<HTMLCanvasElement>();
  let width = $state(400);
  let height = $state(340);
  let points: { x: number; y: number }[] = [];
  const palette = ["#58a6ff", "#f78166", "#3fb950", "#d2a8ff", "#ffa657", "#39c5cf", "#ff7b72", "#79c0ff", "#e3b341", "#a5d6ff"];

  $effect(() => {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr; canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0d1117"; ctx.fillRect(0, 0, width, height);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < coords.length; i += 2) {
      minX = Math.min(minX, coords[i]); maxX = Math.max(maxX, coords[i]);
      minY = Math.min(minY, coords[i + 1]); maxY = Math.max(maxY, coords[i + 1]);
    }
    const spanX = maxX - minX, spanY = maxY - minY;
    const scale =
      spanX === 0 && spanY === 0
        ? 1
        : spanY === 0
          ? (width - 48) / spanX
          : spanX === 0
            ? (height - 48) / spanY
            : Math.min((width - 48) / spanX, (height - 48) / spanY);
    const midX = (minX + maxX) / 2, midY = (minY + maxY) / 2;
    points = [];
    for (let i = 0; i < coords.length / 2; i++) {
      const x = width / 2 + (coords[i * 2] - midX) * scale;
      const y = height / 2 - (coords[i * 2 + 1] - midY) * scale;
      points.push({ x, y });
      ctx.fillStyle = labels[i] >= 0 ? palette[labels[i] % palette.length] : "#697583";
      ctx.globalAlpha = highlighted === null || highlighted === i ? 0.9 : 0.4;
      ctx.beginPath(); ctx.arc(x, y, highlighted === i ? 6 : 3.5, 0, 2 * Math.PI); ctx.fill();
      if (highlighted === i) { ctx.strokeStyle = "white"; ctx.lineWidth = 2; ctx.stroke(); }
    }
    ctx.globalAlpha = 1;
  });
  onMount(() => {
    if (!canvas) return;
    const observer = new ResizeObserver(([entry]) => {
      width = Math.max(1, entry.contentRect.width); height = Math.max(1, entry.contentRect.height);
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  });
  function hover(event: MouseEvent) {
    const rect = canvas!.getBoundingClientRect();
    const x = event.clientX - rect.left, y = event.clientY - rect.top;
    let nearest: number | null = null, best = 144;
    points.forEach((p, i) => { const d = (p.x - x) ** 2 + (p.y - y) ** 2; if (d < best) { best = d; nearest = i; } });
    onhighlight?.(nearest);
  }
</script>
<canvas bind:this={canvas} aria-label={title} onmousemove={hover} onmouseleave={() => onhighlight?.(null)}></canvas>
<style>
  canvas { display: block; width: 100%; height: 340px; border-radius: 0 0 10px 10px; }
</style>

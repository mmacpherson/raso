<script lang="ts">
  import { GRADIENT_CSS, type Legend } from "../colouring";
  let { legend }: { legend: Legend } = $props();
</script>

<div class="legend" aria-label="Color legend">
  {#if legend.kind === "groups"}
    <ul>
      {#each legend.items as item}<li>
          <span class="swatch" style:background={item.colour}></span>{item.label}
        </li>{/each}
    </ul>
  {:else}
    <div class="ramp">
      <span>{legend.low}</span>
      <span class="bar" style:background={GRADIENT_CSS}></span>
      <span>{legend.high}</span>
    </div>
  {/if}
</div>

<style>
  .legend {
    margin: 12px 4px 4px;
    color: var(--muted);
    font-size: 12.5px;
  }
  ul {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 16px;
    list-style: none;
    margin: 0;
    padding: 0;
  }
  li {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .swatch {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
  }
  .ramp {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .bar {
    flex: 0 0 160px;
    height: 10px;
    border-radius: 5px;
  }
</style>

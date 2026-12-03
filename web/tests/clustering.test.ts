import { beforeAll, expect, test } from "bun:test";
import init, * as wasm from "../src/wasm/raso_wasm";
import { cluster, CLUSTER_METHODS } from "../src/lib/clustering";

beforeAll(async () => { await init({ module_or_path: await Bun.file(new URL("../src/wasm/raso_wasm_bg.wasm", import.meta.url)).arrayBuffer() }); });
const input = {data: new Float64Array([0,0, .1,.2, .3,-.1, 10,9, 10.1,9.2, 9.9,8.8]), nSamples:6, nFeatures:2};
const options = { nClusters:2, eps:0.6, minSamples:2, minClusterSize:2, metric:"euclidean", linkage:"ward", covarianceType:"full", seed:42 };
for (const method of ["hdbscan", "kmeans", "dbscan", "agglomerative", "gmm"] as const) {
  test(`${method} produces shared source-space labels`, () => {
    const original=input.data.slice();
    expect(CLUSTER_METHODS.some(m=>m.id===method)).toBe(true);
    const result=cluster(method,input,options,wasm);
    expect(result.labels.length).toBe(6);
    expect(result.labels.every(v=>Number.isInteger(v)&&v>=-1)).toBe(true);
    expect(input.data).toEqual(original);
    expect(result.elapsedMs).toBeGreaterThanOrEqual(0);
  });
}
test("clusterers report invalid parameters rather than trapping",()=>{
 expect(()=>cluster("kmeans",input,{...options,nClusters:0},wasm)).toThrow();
 expect(()=>cluster("dbscan",input,{...options,eps:-1},wasm)).toThrow();
 expect(()=>cluster("agglomerative",input,{...options,metric:"cosine"},wasm)).toThrow();
 expect(()=>cluster("gmm",input,{...options,covarianceType:"bad"},wasm)).toThrow();
 expect(cluster("kmeans",input,options,wasm).labels.length).toBe(6);
});

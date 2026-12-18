import cases from "./fixtures/comparison.json";
import { describe, expect, it } from "vitest";
import { differences, freeze } from "../src/lib/compare";
import type { Status } from "../src/lib/types";

function status() {
  const turn = (id: number, queue_us: number, prefill_us: number, worker_ttft_us: number) => ({
    id, api: "chat", stop: "end", generated: 70, prompt_tokens: 1000, cached: 200, processed: 800,
    timing: { queue_us, prefill_us, worker_ttft_us, total_us: 3200000, excerpt: "PRIVATE_SENTINEL" },
  });
  return { schema_version: 1, generation: "18446744073709551615", turn_diagnostics: true, model: {id:"local"},
    finished: [turn(41,100000,1200000,1300000),turn(42,900000,400000,500000)] } as unknown as Status;
}
describe("Frozen local turns", () => {
  it("keeps a tie, signs, nested phases and exact large counts", () => {
    const rows = freeze(status());
    const a=rows[0]!, b=rows[1]!;
    expect(differences(a,b)).toEqual({processed:0,generated:0,total_us:0,queue_us:800000,prefill_us:-800000,worker_first_us:-800000});
    for (const fixture of cases) {
      const snapshot = status();
      const last = snapshot.finished![1]!;
      if (fixture.generated != null) last.generated = fixture.generated;
      if (fixture.stop) last.stop = fixture.stop;
      Object.assign(last.timing!, fixture.timing);
      const [x,y] = freeze(snapshot);
      const diff = fixture.swap ? differences(y!,x!) : differences(x!,y!);
      if (fixture.stop) expect(diff).toBeNull();
      else expect(diff![fixture.field],fixture.case).toBe(fixture.expected);
    }
  });
  it("rejects unavailable, ambiguous and malformed snapshots", () => {
    const s=status();
    const row=s.finished![0]!;
    const full=Array.from({length:20},(_,i)=>({...row,id:i+1}));
    expect(freeze({...s,finished:full})).toHaveLength(20);
    for(const patch of [{finished:[]},{finished:[row]},{finished:[row,row]},{finished:[...full,row]},
      {remote:true},{pool:{}},{pod:{}},{turn_diagnostics:false},{generation:123},{generation:"18446744073709551616"},
      {finished:[row,{...row,id:Number.MAX_SAFE_INTEGER+1}]},{finished:[row,{...row,id:0}]}]){
      expect(freeze({...s,...patch} as Status)).toHaveLength(0);
    }
  });
  it("drops content and controls and survives rotation", () => {
    const s=status();
    s.finished![0]!.stop="\u001b[31mPRIVATE_SENTINEL";
    const pair=freeze(s);
    s.finished![0]!.generated=22;
    s.finished!.splice(0);
    expect(pair[0]!.generated).toBe(70);
    expect(JSON.stringify(pair)).not.toContain("PRIVATE_SENTINEL");
    expect(pair[0]!.terminal).toBe("unknown");
    expect(differences(pair[0]!,pair[1]!)).toBeNull();
  });
});

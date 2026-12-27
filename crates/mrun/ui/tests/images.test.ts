import { describe, expect, it } from "vitest";
import { MAX_TOOL_IMAGES, blocks, content, imageTokens, keepResult, readAttachment, resultContent } from "../src/lib/attach";
import type { Message, ToolCall } from "../src/lib/types";

describe("images a tool returns (028)", () => {
  const call = (): ToolCall => ({ id: "t", name: "browser__browser_screenshot", input: {}, state: "done" });
  const png = (n: number) => ({ media: "image/png", data: "A".repeat(n) });

  it("go to a model that reads them, after the text; another gets a note", () => {
    const c = call();
    keepResult([], c, "the page", [png(4)]);
    expect(resultContent(c, true)).toEqual([
      { type: "text", text: "the page" },
      { type: "image", source: { type: "base64", media_type: "image/png", data: "AAAA" } },
    ]);
    expect(resultContent(c, false)).toBe("the page\n[1 image not sent: the model reads no images]");
    keepResult([], c, "", [png(4)]);
    expect((resultContent(c, true) as object[]).length).toBe(1);
    keepResult([], c, "text only");
    expect(c.images).toBeUndefined();
    expect(resultContent(c, true)).toBe("text only");
  });

  it("stay within what one chat holds; a call run again counts once", () => {
    const [a, b] = [call(), call()];
    const chat = [{ role: "assistant", text: "", tools: [a, b] }] as Message[];
    keepResult(chat, a, "one", [png(MAX_TOOL_IMAGES - 8)]);
    keepResult(chat, b, "two", [png(4), png(8), png(4)]);
    expect(b.images?.length).toBe(2);
    expect(b.result).toBe("two\n[1 image not kept: this chat holds 12 MB of tool images]");
    keepResult(chat, a, "again", [png(MAX_TOOL_IMAGES - 8)]);
    expect(a.images?.length).toBe(1);
    keepResult(chat, b, "", [png(MAX_TOOL_IMAGES)]);
    expect(b.images).toBeUndefined();
    expect(b.result).toBe("[1 image not kept: this chat holds 12 MB of tool images]");
  });
});

describe("images in the chat (009)", () => {
  it("counts tokens as the server's resize_v1 does", () => {
    expect(imageTokens(1568, 992)).toBe(31 * 49);
    expect(imageTokens(4000, 3000)).toBeLessThanOrEqual(2560);
    expect(imageTokens(10, 10)).toBeGreaterThanOrEqual(64);
  });

  it("sends images as image blocks ahead of the text, and files stay text", () => {
    const image = { name: "shot.png", text: "", bytes: 3, tokens: 64, estimated: false, image: { media: "image/png", data: "AAA=" } };
    const file = { name: "a.rs", text: "fn a() {}", bytes: 9, tokens: 3, estimated: false };
    const m = { text: "what's wrong?", attachments: [image, file] };
    const b = blocks(m) as Record<string, any>[];
    expect(b[0]).toEqual({ type: "image", source: { type: "base64", media_type: "image/png", data: "AAA=" } });
    expect(b[1]!.type).toBe("text");
    expect(b[1]!.text).toContain("fn a() {}");
    expect(content(m)).not.toContain("AAA=");
    expect(blocks({ text: "hi" })).toBe("hi");
  });

  it("refuses images when the model reads none", async () => {
    const file = new File([new Uint8Array([137, 80, 78, 71])], "x.png", { type: "image/png" });
    const read = await readAttachment(file, false);
    expect(read.ok).toBe(false);
    if (!read.ok) expect(read.reason).toBe("The served model reads no images.");
    const bmp = new File([new Uint8Array([1])], "x.bmp", { type: "image/bmp" });
    const r2 = await readAttachment(bmp, true);
    expect(r2.ok).toBe(false);
  });
});

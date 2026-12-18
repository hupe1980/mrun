import { estimate, type Read } from "./attach";

// Explicit, single-file subset of Agent Skills. Metadata never grants authority.
export async function readSkill(file: File): Promise<Read> {
  const refuse = (reason: string): Read => ({ ok: false, name: "Skill", reason });
  if (file.name !== "SKILL.md" || file.size > 65536) return refuse("Choose a SKILL.md up to 64 KiB.");
  try {
    const source = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer()).replaceAll("\r\n", "\n");
    const end = source.indexOf("\n---\n", 4);
    if (
      !source.startsWith("---\n") ||
      end < 0 ||
      new TextEncoder().encode(source.slice(4, end)).length > 8192 ||
      source.includes("\0")
    )
      return refuse("Expected YAML metadata between --- lines, up to 8 KiB.");
    const { parse } = await import("yaml");
    const { name, description } = parse(source.slice(4, end), { schema: "failsafe", maxAliasCount: 0, logLevel: "error" });
    if (typeof name !== "string" || name.length > 64 || !/^[a-z0-9]+(-[a-z0-9]+)*$/.test(name))
      return refuse("Use a lowercase skill name with single hyphens, up to 64 characters.");
    if (typeof description !== "string" || !description.trim() || description.length > 1024)
      return refuse("Include a description up to 1,024 characters.");
    const body = source.slice(end + 5).trim();
    if (!body) return refuse("Include instructions after the metadata.");
    const text = `Apply these instructions to this request.\n\n${body}`;
    return {
      ok: true,
      attachment: { name: `Skill · ${name}`, text, tokens: estimate(file.size), estimated: true, bytes: file.size },
    };
  } catch {
    return refuse("Check UTF-8 and YAML metadata. Aliases are unsupported.");
  }
}

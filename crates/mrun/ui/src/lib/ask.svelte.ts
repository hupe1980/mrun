// Confirmations in the window's own sheet: the native window's webview has no `confirm()` (it
// returns false at once), so every question goes through here, in the browser too.

interface Options {
  detail?: string;
  /** For what cannot be undone or ends something others use: red, and Enter cancels. */
  destructive?: boolean;
}

export interface Question extends Options {
  title: string;
  /** The buttons after Cancel, the main one last, e.g. "Eject". */
  choices: string[];
  /** The button picked; `null` on Cancel or Esc. */
  answer: (choice: string | null) => void;
}

export const asking = $state<{ question: Question | null }>({ question: null });

/** Asks and resolves the button picked, `null` on Cancel or Esc. */
export function choose(title: string, choices: string[], options: Options = {}): Promise<string | null> {
  return new Promise((resolve) => {
    asking.question = {
      title,
      choices,
      ...options,
      answer: (choice) => {
        asking.question = null;
        resolve(choice);
      },
    };
  });
}

/** Asks and resolves `true` on the confirming button, `false` on Cancel or Esc. */
export async function ask(title: string, ok: string, options: Options = {}): Promise<boolean> {
  return (await choose(title, [ok], options)) !== null;
}

// The window's page is served by the machine it describes, so the browser knows its system.

/** Whether this is a Mac: only Macs form pools. */
export const isMac = !navigator.platform.startsWith("Linux");

/** "this Mac", or "this computer" on Linux. */
export const here = isMac ? "this Mac" : "this computer";

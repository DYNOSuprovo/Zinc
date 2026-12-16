// only the constants the copied components import, from ui/apps/chat's ui.constants.ts and auto-scroll.constants.ts

/** Data attributes the UI sets on the document. */
export const UI_DATA_ATTRS = {
	HIGHLIGHT_THEME_PREVIEW: 'data-highlight-theme-preview'
} as const;

/** How long a collapsible's body takes to expand or collapse; matches the region's CSS transition. The thinking/tool blocks use the shorter COLLAPSIBLE_GENTLE_MS. */
export const COLLAPSIBLE_TRANSITION_MS = 200;

/** Thinking/tool blocks only: a gentler ~150 ms open/close (height + opacity). */
export const COLLAPSIBLE_GENTLE_MS = 150;

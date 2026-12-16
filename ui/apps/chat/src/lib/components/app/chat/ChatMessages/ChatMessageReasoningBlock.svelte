<script lang="ts">
	import { CollapsibleContentBlock, MarkdownContent } from '#lib/components/app/index.ts';
	import { REASONING_SCROLL_AT_BOTTOM_THRESHOLD_PX, SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import type { DatabaseMessageExtra } from '#lib/types/index.ts';
	import { Headliner } from '#lib/utils/headline.ts';

	interface Props {
		/** ZInC: the reasoning text; pending while it streams */
		section: { content: string; pending?: boolean; wasInterrupted?: boolean };
		open: boolean;
		isStreaming: boolean;
		hasReasoningError?: boolean;
		attachments?: DatabaseMessageExtra[];
		onToggle?: () => void;
	}

	let {
		attachments,
		hasReasoningError = false,
		isStreaming,
		onToggle,
		open,
		section
	}: Props = $props();

	const fullHeightBlocks = $derived(
		Boolean(settingsStore.config[SETTINGS_KEYS.FULL_HEIGHT_BLOCKS])
	);

	const currentConfig = settingsStore.config;

	const REASONING_HEADER = 'Reasoning';
	const REASONING_HEADER_PENDING = 'Reasoning...';
	const REASONING_SUBTITLE_ERROR = 'Error';
	const REASONING_SUBTITLE_CANCELLED = 'Cancelled';

	const isPending = $derived(!!section.pending);
	const title = $derived(isPending && isStreaming ? REASONING_HEADER_PENDING : REASONING_HEADER);
	const subtitle = $derived.by(() => {
		if (isPending && !isStreaming) {
			return hasReasoningError ? REASONING_SUBTITLE_ERROR : REASONING_SUBTITLE_CANCELLED;
		}
		if (section.wasInterrupted) {
			return hasReasoningError ? REASONING_SUBTITLE_ERROR : REASONING_SUBTITLE_CANCELLED;
		}
		return isStreaming ? '' : undefined;
	});
	const shimmerTitle = $derived(isPending && isStreaming);

	// ZInC: while it streams, one line under the closed header: what the model is working on
	// (headline.ts reads it off the thinking; no extra model pass) and a timer. Click opens it all.
	let hl = new Headliner();
	let fed = 0;
	let latest = '';
	let shown = $state('');
	let shownAt = 0;
	let startedAt = 0;
	let elapsed = $state(0);
	const live = $derived(isPending && isStreaming && !open && section.content !== '');

	$effect(() => {
		const c = section.content;
		if (c.length < fed) {
			hl = new Headliner();
			fed = 0;
		}
		if (c.length > fed) {
			hl.feed(c.slice(fed));
			fed = c.length;
			latest = hl.head;
		}
	});

	$effect(() => {
		if (!(isPending && isStreaming)) {
			startedAt = 0;
			return;
		}
		startedAt = Date.now();
		shown = '';
		shownAt = 0;
		const timer = setInterval(() => {
			const now = Date.now();
			elapsed = (now - startedAt) / 1000;
			// a headline stays up for a moment before the next one replaces it
			if (latest !== shown && now - shownAt >= 800) {
				shown = latest;
				shownAt = now;
			}
		}, 250);
		return () => clearInterval(timer);
	});

	let scrollEl: HTMLDivElement | undefined = $state();

	const SCROLL_BOTTOM_THRESHOLD_PX = REASONING_SCROLL_AT_BOTTOM_THRESHOLD_PX;

	let userScrolledUp = $state(false);
	let lastScrollTop = 0;
	let pendingFrame: number | null = null;

	function isAtBottom(): boolean {
		if (!scrollEl) return false;
		return (
			scrollEl.scrollHeight - scrollEl.clientHeight - scrollEl.scrollTop <=
			SCROLL_BOTTOM_THRESHOLD_PX
		);
	}

	function scrollToBottomOnFrame() {
		if (pendingFrame !== null || !scrollEl || userScrolledUp) return;
		pendingFrame = requestAnimationFrame(() => {
			pendingFrame = null;
			// User may scroll between scheduling and paint.
			if (scrollEl && !userScrolledUp) {
				scrollEl.scrollTop = scrollEl.scrollHeight;
			}
		});
	}

	function handleScrollEvent() {
		if (!scrollEl) return;
		const isScrollingUp = scrollEl.scrollTop < lastScrollTop;
		if (isScrollingUp && !isAtBottom()) {
			userScrolledUp = true;
		} else if (isAtBottom()) {
			userScrolledUp = false;
		}
		lastScrollTop = scrollEl.scrollTop;
	}

	$effect(() => {
		void section.content;
		if (!scrollEl || !isPending || !isStreaming) return;
		scrollToBottomOnFrame();
	});

	$effect(() => {
		// Layout shifts that don't change section.content (markdown re-parse,
		// syntax-highlight settle, image loads).
		if (!scrollEl || !isPending || !isStreaming) return;
		const observer = new MutationObserver(() => scrollToBottomOnFrame());
		observer.observe(scrollEl, {
			characterData: true,
			childList: true,
			subtree: true
		});
		return () => observer.disconnect();
	});

	$effect(() => {
		// Pin to bottom at the start of each round.
		if (!isPending) {
			userScrolledUp = false;
			lastScrollTop = 0;
		}
	});
</script>

<CollapsibleContentBlock
	class="my-2"
	gentle
	{onToggle}
	{open}
	pinnedChevron
	{shimmerTitle}
	{subtitle}
	{title}
>
	<div
		bind:this={scrollEl}
		class={['reasoning-content', !fullHeightBlocks && 'is-clamped']}
		onscroll={handleScrollEvent}
	>
		{#if currentConfig.renderThinkingAsMarkdown}
			<MarkdownContent {attachments} class="text-muted-foreground" content={section.content} />
		{:else}
			<div
				class="text-body-sm leading-relaxed wrap-break-word whitespace-pre-wrap text-muted-foreground"
			>
				{section.content}
			</div>
		{/if}
	</div>
</CollapsibleContentBlock>

{#if live}
	<!-- ZInC: click opens the full trace, as the header does -->
	<button
		class="reasoning-preview -mt-1 mb-2 block w-full cursor-pointer truncate border-l border-muted-foreground/25 pl-3 text-left text-caption leading-snug text-muted-foreground"
		data-slot="zinc-reasoning-preview"
		onclick={onToggle}
		type="button"
	>
		{shown || 'Thinking'} · {elapsed.toFixed(1)}s
	</button>
{/if}

<style>
	.reasoning-content.is-clamped {
		/* page zoom shrinks the viewport, keep the box inside it */
		max-height: min(28rem, 50dvh);
		overflow-y: auto;
		scrollbar-gutter: stable;
		padding-right: 0.25rem;
	}
</style>

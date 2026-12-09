<script lang="ts">
	import ChatMessage from './ChatMessage/ChatMessage.svelte';
	import type { ChatMessageActions, DatabaseMessage } from '#lib/types/index.ts';

	interface Props {
		chatActions: ChatMessageActions;
		class?: string;
		/** A message arriving after the list mounted fades in briefly; landing rows do not. */
		fadeIn?: boolean;
		/** Mount right away instead of waiting for the row to near the viewport. */
		eager?: boolean;
		isLastAssistantMessage?: boolean;
		isLastUserMessage?: boolean;
		message: DatabaseMessage;
		nextAssistantMessage?: DatabaseMessage | null;
	}

	let {
		chatActions,
		class: className = '',
		fadeIn = false,
		eager = false,
		isLastAssistantMessage = false,
		isLastUserMessage = false,
		message,
		nextAssistantMessage = null
	}: Props = $props();

	let mounted = $state(false);
	let wrapperEl: HTMLDivElement | undefined = $state();

	let shouldMount = $derived(mounted || eager);

	$effect(() => {
		if (eager) mounted = true;
	});

	$effect(() => {
		if (shouldMount || !wrapperEl) return;
		const observer = new IntersectionObserver(
			(entries) => {
				if (entries.some((entry) => entry.isIntersecting)) {
					mounted = true;
					observer.disconnect();
				}
			},
			// pre-mount a couple of viewport heights ahead of the scroll
			// position so a fast scroll never meets an empty row
			{ rootMargin: '200% 0px' }
		);
		observer.observe(wrapperEl);
		return () => observer.disconnect();
	});

</script>

<div
	bind:this={wrapperEl}
	class={['chat-message', eager && 'chat-message--eager', fadeIn && 'chat-message--fade-in']}
>
	{#if shouldMount}
		<ChatMessage
			{chatActions}
			class={className}
			{isLastAssistantMessage}
			{isLastUserMessage}
			{message}
			{nextAssistantMessage}
		/>
	{/if}
</div>

<style>
	/*
	 * The browser skips layout and paint for messages outside the
	 * viewport. contain-intrinsic-size reuses the last rendered size
	 * once known; 500px sizes messages that have never been rendered.
	 */
	.chat-message {
		--chat-message-intrinsic-size: 500px;
		content-visibility: auto;
		contain-intrinsic-size: auto var(--chat-message-intrinsic-size);
	}

	/*
	 * A freshly created row is skipped for a frame until its viewport
	 * proximity is determined, so the rows a conversation lands on would paint
	 * as empty placeholders. They sit at the bottom anyway, so lay them out.
	 */
	.chat-message--eager {
		content-visibility: visible;
	}

	/* Short fade-in for a message that arrives after the list mounted. */
	.chat-message--fade-in {
		animation: chat-message-fade-in 150ms ease-out;
	}

	@keyframes chat-message-fade-in {
		from { opacity: 0; }
		to { opacity: 1; }
	}

	@media (prefers-reduced-motion: reduce) {
		.chat-message--fade-in { animation: none; }
	}
</style>

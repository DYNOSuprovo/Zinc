<script lang="ts">
	import LazyChatMessage from './LazyChatMessage.svelte';
	import { LANDING_EAGER_ROWS } from '#lib/constants/index.ts';
	import { MessageRole } from '#lib/enums/index.ts';
	import { chatStore, conversationsStore } from '#lib/stores/index.ts';
	import type { ChatMessageActions, DatabaseMessage } from '#lib/types/index.ts';
	import { copyToClipboard } from '#lib/utils/index.ts';

	interface Props {
		messages?: DatabaseMessage[];
		onMessagesReady?: (messageCount: number) => void;
	}

	let { messages = [], onMessagesReady }: Props = $props();

	const chatActions: ChatMessageActions = {
		copy: async (message: DatabaseMessage) => {
			await copyToClipboard(message.content, 'Message copied to clipboard');
		},
		regenerate: async (message: DatabaseMessage) => {
			await chatStore.regenerateMessageWithBranching(message.id);
		}
	};

	let displayMessages = $derived.by(() => {
		const shown = messages.filter((m) => m.role !== MessageRole.SYSTEM);
		const lastAssistant = shown.findLastIndex((m) => m.role === MessageRole.ASSISTANT);
		return shown.map((message, i) => ({
			isLastAssistantMessage: i === lastAssistant,
			isLastUserMessage: i === lastAssistant - 1 && message.role === MessageRole.USER,
			message,
			next: shown[i + 1]
		}));
	});

	// Ids present when this list was created (the keyed block recreates it per
	// conversation): history, which stays still. Only later arrivals fade in.
	// svelte-ignore state_referenced_locally
	const settledIds = new Set(messages.map((m) => m.id));

	$effect(() => {
		onMessagesReady?.(displayMessages.length);
	});
</script>

<!-- Re-created per conversation, so each one starts from fresh rows that
     mount eagerly at its bottom. -->
{#key conversationsStore.activeConversation?.id ?? 'new'}
	<div class="chat-messages">
		{#each displayMessages as { isLastAssistantMessage, isLastUserMessage, message, next }, index (message.id)}
			<LazyChatMessage
				{chatActions}
				class="mx-auto mt-8 w-full max-w-3xl"
				eager={index >= displayMessages.length - LANDING_EAGER_ROWS}
				fadeIn={!settledIds.has(message.id)}
				{isLastAssistantMessage}
				{isLastUserMessage}
				{message}
				nextAssistantMessage={next?.role === MessageRole.ASSISTANT ? next : null}
			/>
		{/each}
	</div>
{/key}

<style>
	/* Compositor-friendly opacity fade; the keyed block re-creates the list per
	 * conversation, so the animation plays on every navigation into a chat. */
	.chat-messages {
		animation: chat-messages-fade-in 150ms ease-out;
	}

	@keyframes chat-messages-fade-in {
		from {
			opacity: 0;
		}
		to {
			opacity: 1;
		}
	}

	@media (prefers-reduced-motion: reduce) {
		.chat-messages {
			animation: none;
		}
	}
</style>

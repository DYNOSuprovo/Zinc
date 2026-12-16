<script lang="ts">
	import { Button } from '#lib/llama-ui/components/ui/button/index.ts';
	import { Square, Zap } from '@lucide/svelte';
	import {
		ChatFormActionsAdd,
		ChatFormActionSubmit,
		ZincContextGauge,
		ZincThinkingLevel,
		ZincToolsMode
	} from '#lib/components/app/index.ts';
	import { CHAT_FORM_CONTROLS_FADE_MS, CHAT_FORM_CONTROLS_GROW_MS } from '#lib/constants/index.ts';
	import { setChatFormActionsContext } from '#lib/contexts/index.ts';
	import { conversationsStore, deviceStore } from '#lib/stores/index.ts';
	import { cubicInOut } from 'svelte/easing';
	import { fade } from 'svelte/transition';

	interface Props {
		canSend?: boolean;
		class?: string;
		disabled?: boolean;
		/** Lay the actions out in the row around them, the add button first, the rest last. */
		inline?: boolean;
		isLoading?: boolean;
		showAddButton?: boolean;
		onFileUpload?: () => void;
		onFolderUpload?: () => void;
		onFilesSelect?: (files: File[]) => void;
		onAnswerNow?: () => void;
		onStop?: () => void;
	}

	let {
		canSend = false,
		class: className = '',
		disabled = false,
		inline = false,
		isLoading = false,
		onFilesSelect,
		onFileUpload,
		onFolderUpload,
		onAnswerNow,
		onStop,
		showAddButton = true
	}: Props = $props();

	let showStop = $derived(isLoading && !canSend);
	// Zinc: "Answer now" only while the model thinks or a tool runs: the last message is
	// still streaming and has no answer text yet (thinking), or a tool step is open/waiting
	let showAnswerNow = $derived.by(() => {
		if (!showStop) return false;
		const last = conversationsStore.activeMessages.at(-1);
		if (!last) return false;
		if (last.tools?.length) {
			const open = last.tools.some((t) => t.waiting || !('summary' in t && t.summary));
			if (open || !last.content) return true;
		}
		return !!last.reasoningContent && !last.content;
	});

	setChatFormActionsContext({
		get disabled() {
			return disabled;
		},
		get onFilesSelect() {
			return onFilesSelect;
		},
		get onFileUpload() {
			return onFileUpload;
		},
		get onFolderUpload() {
			return onFolderUpload;
		}
	});
</script>

<div
	style:container-type={inline ? undefined : 'inline-size'}
	class={[
		inline ? 'contents' : 'flex w-full items-center gap-3',
		className,
		!showAddButton && 'justify-end'
	]}
>
	{#if showAddButton}
		<div class={['flex items-center gap-2', inline ? 'order-first' : 'mr-auto']}>
			<ChatFormActionsAdd />
		</div>
	{/if}

	<!-- ZInC: the tools and the thinking level where the model was; the context dial as upstream's -->
	<div
		in:fade={{
			delay: CHAT_FORM_CONTROLS_FADE_MS + CHAT_FORM_CONTROLS_GROW_MS,
			duration: CHAT_FORM_CONTROLS_FADE_MS,
			easing: cubicInOut
		}}
		out:fade={{ duration: CHAT_FORM_CONTROLS_FADE_MS, easing: cubicInOut }}
		class="flex items-center gap-0.5 md:mr-2 md:gap-1.5"
	>
		{#if conversationsStore.mode === 'full'}
			<ZincToolsMode {disabled} />
		{/if}
		<ZincThinkingLevel {disabled} />
		{#if !deviceStore.isMobile}
			<ZincContextGauge />
		{/if}
	</div>

	{#if showStop}
		{#if showAnswerNow}
			<Button
				class="group h-8 rounded-full px-3 py-0 max-md:h-9! text-xs font-medium hover:bg-accent!"
				onclick={onAnswerNow}
				type="button"
				variant="secondary"
			>
				<Zap class="size-icon-sm fill-current" />
				<span>Answer now</span>
			</Button>
		{/if}
		<Button
			class="group size-8 rounded-full p-0 max-md:size-9 hover:bg-destructive/10!"
			onclick={onStop}
			type="button"
			variant="secondary"
		>
			<span class="sr-only">Stop</span>

			<Square
				class="size-icon-md fill-muted-foreground stroke-muted-foreground group-hover:fill-destructive group-hover:stroke-destructive hover:fill-destructive hover:stroke-destructive"
			/>
		</Button>
	{:else}
		<ChatFormActionSubmit {canSend} {disabled} />
	{/if}
</div>

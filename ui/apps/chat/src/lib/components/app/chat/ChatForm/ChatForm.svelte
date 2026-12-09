<script lang="ts">
	import { Maximize, Minimize } from '@lucide/svelte';
	import {
		ActionIcon,
		ChatAttachmentsList,
		ChatFormActions,
		ChatFormInput,
		ChatFormInputFileInputInvisible
	} from '#lib/components/app/index.ts';
	import {
		CHAT_FORM_PLAIN_GAP_PX,
		CHAT_FORM_ROW_HEIGHT_PX,
		CHAT_FORM_SINGLE_ROW_MAX_TEXT_LINES,
		ICON_CLASS_DEFAULT,
		OPEN_OVERLAY_SELECTOR,
		SETTING_CONFIG_DEFAULT
	} from '#lib/constants/index.ts';
	import { KeyboardKey, MimeTypeText } from '#lib/enums/index.ts';
	import { useChatFormExpansion } from '#lib/hooks/use-chat-form-expansion.svelte.ts';
	import { conversationsStore, deviceStore, settingsStore, uiStore } from '#lib/stores/index.ts';
	import type { ChatUploadedFile, DatabaseMessageExtra } from '#lib/types/index.ts';
	import { isIMEComposing } from '#lib/utils/index.ts';
	import { untrack } from 'svelte';
	import type { ClassValue } from 'svelte/elements';

	interface Props {
		attachments?: DatabaseMessageExtra[];
		uploadedFiles?: ChatUploadedFile[];
		value?: string;
		class?: ClassValue;
		disabled?: boolean;
		/** Grow into a large editor once the message holds markdown or several lines. */
		expandable?: boolean;
		isLoading?: boolean;
		placeholder?: string;
		showAddButton?: boolean;
		onAttachmentRemove?: (index: number) => void;
		onFilesAdd?: (files: File[]) => void;
		onAnswerNow?: () => void;
		onStop?: () => void;
		onSubmit?: () => void;
		onUploadedFileRemove?: (fileId: string) => void;
		onValueChange?: (value: string) => void;
	}

	let {
		attachments = [],
		class: className = '',
		disabled = false,
		expandable = false,
		isLoading = false,
		onAttachmentRemove,
		onFilesAdd,
		onAnswerNow,
		onStop,
		onSubmit,
		onUploadedFileRemove,
		onValueChange,
		placeholder = 'Type a message...',
		showAddButton = true,
		uploadedFiles = $bindable([]),
		value = $bindable('')
	}: Props = $props();

	let fileInputRef: ChatFormInputFileInputInvisible | undefined = $state(undefined);
	let folderInputRef: ChatFormInputFileInputInvisible | undefined = $state(undefined);
	let inputRef: ChatFormInput | undefined = $state(undefined);

	// plain chat: the card rests down in the room of the row under it (upstream's agent row)
	const cardDrop = CHAT_FORM_ROW_HEIGHT_PX - CHAT_FORM_PLAIN_GAP_PX;

	let currentConfig = $derived(settingsStore.config);
	let pasteLongTextToFileLength = $derived.by(() => {
		const n = Number(currentConfig.pasteLongTextToFileLen);
		return Number.isNaN(n) ? Number(SETTING_CONFIG_DEFAULT.pasteLongTextToFileLen) : n;
	});
	let hasLoadingAttachments = $derived(uploadedFiles.some((f) => f.isLoading));
	let hasAttachments = $derived(
		(attachments && attachments.length > 0) || (uploadedFiles && uploadedFiles.length > 0)
	);
	let canSubmit = $derived(value.trim().length > 0 || hasAttachments);

	const EXPANDED_SHEET_FILL = 'max-md:bg-(--chat-form-sheet-fill)';

	let cardEl: HTMLDivElement | undefined = $state();
	let actionsEl: HTMLDivElement | undefined = $state();

	const expansion = useChatFormExpansion({
		focusInput: () => inputRef?.focus(),
		getActions: () => actionsEl,
		getCard: () => cardEl,
		getContent: () => inputRef?.getContentDOM(),
		getEditorBox: () => inputRef?.getBox(),
		getResetKey: () => conversationsStore.activeConversation?.id,
		getValue: () => value,
		isEnabled: () => expandable
	});
	let isExpanded = $derived(expansion.isExpanded);

	// One line of text shares the actions' row; a second line, or one that wraps beside the
	// actions, takes the two rows, until the text is shorter than where it wrapped
	let textHeight = $state<number | null>(null);
	let wrappedAtLength = Infinity;
	let lastLength = 0;
	let canBeSingleRow = $derived(
		!deviceStore.isMobile && !isExpanded && !hasAttachments && !value.includes('\n')
	);
	let isSingleRow = $state(untrack(() => canBeSingleRow));

	$effect(() => {
		void textHeight;
		const length = value.length;
		if (!length && lastLength) wrappedAtLength = Infinity;
		lastLength = length;
		if (!canBeSingleRow) {
			isSingleRow = false;
			return;
		}
		const fitsOneLine = textLines() < CHAT_FORM_SINGLE_ROW_MAX_TEXT_LINES;
		if (isSingleRow && !fitsOneLine) {
			isSingleRow = false;
			wrappedAtLength = length;
		} else if (!isSingleRow && length < wrappedAtLength) {
			isSingleRow = true;
		}
	});

	let expandToggleClass = $derived(
		[
			'absolute top-2.5 right-2.5 z-10 h-8 w-8 rounded-full text-muted-foreground transition-opacity duration-150',
			isExpanded
				? 'max-md:top-safe-2.5 max-md:right-[calc(0.625rem+var(--chat-form-side-inset,0.5rem))]'
				: 'opacity-0 group-hover/chat-form:opacity-100 focus-visible:opacity-100 [@media(hover:none)]:opacity-100'
		].join(' ')
	);

	/** Lines the text takes up as laid out now. */
	function textLines(): number {
		const content = inputRef?.getContentDOM();
		const lineHeight = content ? parseFloat(getComputedStyle(content).lineHeight) : 0;
		return content && lineHeight ? content.offsetHeight / lineHeight : 0;
	}

	/** Expands for a message put back after a send failed, unless it fits one line. */
	export function expandForMessage() {
		if (value.includes('\n') || textLines() >= CHAT_FORM_SINGLE_ROW_MAX_TEXT_LINES) {
			expansion.expandForMessage();
		}
	}

	export function focus() {
		inputRef?.focus();
	}

	function handleFileRemove(fileId: string) {
		if (fileId.startsWith('attachment-')) {
			const index = parseInt(fileId.replace('attachment-', ''), 10);
			if (!isNaN(index) && index >= 0 && index < attachments.length) onAttachmentRemove?.(index);
		} else {
			onUploadedFileRemove?.(fileId);
		}
	}

	function handleKeydown(event: KeyboardEvent) {
		if (event.key === KeyboardKey.ENTER && !event.shiftKey && !isIMEComposing(event)) {
			const isModifier = event.ctrlKey || event.metaKey;
			// Enter sends and Ctrl/Cmd+Enter adds a line, the other way round when sending on Enter
			// is off or the keyboard is on screen; Shift+Enter always adds one
			const sendOnEnter = currentConfig.sendOnEnter !== false && !deviceStore.isTouch;
			if (isModifier === sendOnEnter) return;
			event.preventDefault();
			submit();
		}
	}

	function handlePaste(event: ClipboardEvent) {
		if (!event.clipboardData) return;
		const files = Array.from(event.clipboardData.items)
			.filter((item) => item.kind === 'file')
			.map((item) => item.getAsFile())
			.filter((file): file is File => file !== null);
		if (files.length > 0) {
			event.preventDefault();
			onFilesAdd?.(files);
			return;
		}
		const text = event.clipboardData.getData(MimeTypeText.PLAIN);
		if (text.length > 0 && pasteLongTextToFileLength > 0 && text.length > pasteLongTextToFileLength) {
			event.preventDefault();
			onFilesAdd?.([new File([text], 'Pasted', { type: MimeTypeText.PLAIN })]);
		}
	}

	$effect(() => {
		if (!uiStore.composerFocusRequested) return;
		uiStore.composerFocusRequested = false;
		setTimeout(() => inputRef?.focus(), 0);
	});

	function submit() {
		if (!canSubmit || disabled || hasLoadingAttachments) return;
		onSubmit?.();
	}

	// Escape stops the reply, wherever the focus is
	function handleBodyKeydown(event: KeyboardEvent) {
		if (event.key !== KeyboardKey.ESCAPE || event.defaultPrevented) return;
		if (document.querySelector(OPEN_OVERLAY_SELECTOR)) return;
		if (!isLoading || isIMEComposing(event)) return;
		event.preventDefault();
		onStop?.();
	}
</script>

<svelte:body onkeydown={handleBodyKeydown} />

<ChatFormInputFileInputInvisible bind:this={fileInputRef} onFileSelect={(f) => onFilesAdd?.(f)} />
<ChatFormInputFileInputInvisible
	bind:this={folderInputRef}
	directory
	onFileSelect={(f) => onFilesAdd?.(f)}
/>

<form
	class={[
		// one flex column in both states, so expanding changes only sizes, which ease
		'relative flex flex-col',
		// expanded, the form never outgrows the room under the tabs (the whole screen on a
		// phone): the page never scrolls, the editor does
		isExpanded &&
			'max-h-[calc(100dvh-var(--chat-tabs-offset,0px)-var(--chat-form-padding-top)-2rem)] max-md:max-h-dvh',
		className
	]}

	onsubmit={(event) => {
		event.preventDefault();
		submit();
	}}
>
	<!-- in plain chat the card rests lower, in the room the agent row keeps (see cardDrop) -->
	<div
		style:--chat-form-card-drop="{cardDrop}px"
		class={[
			'relative z-10 flex min-h-0 shrink flex-col translate-y-(--chat-form-card-drop) md:group-data-[chat-form-lifted]/chat-form-host:translate-y-0',
			'motion-reduce:transition-none'
		]}
	>
		<!-- behind the card the page's background fades in over its upper half and stays solid over
		     its lower half, so messages scrolling under the form are gone by its rounded corners -->
		<div
			aria-hidden="true"
			class="pointer-events-none absolute inset-x-0 top-0 bottom-0 -z-10 bg-linear-to-b from-transparent via-background via-50% to-background md:group-data-[chat-form-lifted]/chat-form-host:hidden"
		></div>

		<div
			bind:this={cardEl}
			class={[
				'chat-form-surface group/chat-form relative flex shrink flex-col overflow-hidden outline-none transition-[min-height,padding,border-radius,border-color,background-color] duration-400 ease-[var(--chat-form-resize-ease,cubic-bezier(0.3,1.12,0.5,1))] motion-reduce:transition-none',
				isSingleRow ? 'rounded-(--chat-form-single-row-radius)' : 'rounded-4xl md:rounded-3xl',
				// on a phone the sheet's animation moves it (see useChatFormExpansion): only its
				// border, hidden on the sheet, fades back in after
				'max-md:transition-[border-color] max-md:duration-200',
				// Expanded, it opens to about half the screen, or on a new chat (where the page
				// sets how far the form drops) to its collapsed height plus that drop, so its top
				// edge stays put. The collapsed height is held at the card's real one while it moves
				'[--chat-form-expanded-min-height:calc(var(--chat-form-drop)+var(--chat-form-collapsed-height))]',
				isExpanded
					? 'min-h-[min(var(--chat-form-expanded-min-height,50dvh),calc(100dvh-var(--chat-tabs-offset,0px)-var(--chat-form-padding-top)-5rem))]'
					: ['min-h-0', expandable && !isSingleRow && 'md:min-h-(--chat-form-collapsed-height)'],
				// the phone sheet's fill is opaque, so Safari's toolbar strip can match it and it
				// needs no backdrop blur, the costliest thing to repaint
				(isExpanded || expansion.isBlurHeld) && 'max-md:backdrop-blur-none',
				isExpanded && [
					// its actions keep the collapsed form's gap from the screen's bottom, or ride
					// 0.5rem above the keyboard (unset, the second term is 0)
					'max-md:min-h-dvh max-md:rounded-none max-md:pb-[max(var(--chat-form-bottom-position,0px),calc(var(--keyboard-inset,-0.5rem)+0.5rem))]',
					// clear of the status bar, which an installed app draws over the page
					'max-md:pt-safe',
					// no rim, ring or visible border along the screen's edges; the border stays
					// transparent so nothing inside shifts by its width
					'max-md:[--glass-edge:transparent] max-md:[--glass-edge-focus:transparent] max-md:[--glass-highlight:transparent]',
					'max-md:border-transparent max-md:focus-within:border-transparent max-md:dark:border-transparent max-md:dark:focus-within:border-transparent',
					EXPANDED_SHEET_FILL
				],
				disabled && 'cursor-not-allowed opacity-60'
			]}
			data-single-row={isSingleRow || undefined}
			data-slot="input-area"
		>
			<!-- a single row has no room for it: a message that fits one row stays in it -->
			{#if expandable && !isSingleRow}
				<ActionIcon
					class={expandToggleClass}
					icon={isExpanded ? Minimize : Maximize}
					iconSize={ICON_CLASS_DEFAULT}
					onclick={expansion.toggle}
					tooltip={isExpanded ? 'Collapse editor' : 'Expand editor'}
				/>
			{/if}

			<ChatAttachmentsList
				bind:uploadedFiles
				{attachments}
				class={isExpanded ? 'py-5 max-md:px-(--chat-form-side-inset)' : 'py-5'}
				limitToSingleRow
				onFileRemove={handleFileRemove}
				style="scroll-padding: 1rem;"
			/>

			<div
				class={[
					'relative flex flex-1 shadow-(--elevation-control) transition-shadow focus-within:shadow-(--elevation-surface)',
					// the add button, the text and the rest of the actions, or the text above them
					isSingleRow
						? 'items-center gap-2 rounded-(--chat-form-single-row-radius) px-3 py-2.5'
						: 'min-h-12 flex-col rounded-4xl py-2 pb-2.25 md:rounded-3xl md:py-3!',
					// the phone sheet is wider than the collapsed card by the page's side inset: its
					// content is inset by as much, so nothing reflows while it moves
					isExpanded && 'max-md:px-(--chat-form-side-inset)',
					// the sheet meets the screen's edges: no corners, and no shadow along them
					isExpanded && 'max-md:rounded-none max-md:shadow-none max-md:focus-within:shadow-none'
				]}
			>
				<ChatFormInput
					bind:contentHeight={textHeight}
					bind:this={inputRef}
					bind:value
					class={isSingleRow ? 'pr-1' : ['px-5 py-1.5 md:pt-0', expandable && 'pr-12']}
					compact={isSingleRow}
					{disabled}
					expanded={isExpanded}
					onInput={() => onValueChange?.(value)}
					onKeydown={handleKeydown}
					onPaste={handlePaste}
					{placeholder}
				/>

				<!-- its own box, so the phone sheet can hold it by the bottom edge while it moves -->
				<div bind:this={actionsEl} class={isSingleRow ? 'contents' : 'relative mt-auto'}>
					<ChatFormActions
						canSend={canSubmit}
						class={isSingleRow ? undefined : 'px-3'}
						{disabled}
						inline={isSingleRow}
						{isLoading}
						onFilesSelect={(f) => onFilesAdd?.(f)}
						onFileUpload={() => fileInputRef?.click()}
						onFolderUpload={() => folderInputRef?.click()}
						{onAnswerNow} {onStop}
						{showAddButton}
					/>
				</div>
			</div>
		</div>
	</div>

	<!-- iOS Safari tints its bottom toolbar from a solid fixed element at the screen's bottom
	     edge: this strip carries the sheet's fill while it rests -->
	{#if isExpanded && !expansion.isSheetMoving && deviceStore.isIOSSafari}
		<div
			aria-hidden="true"
			class={[
				'pointer-events-none fixed inset-x-0 bottom-0 -z-10 h-3 md:hidden',
				EXPANDED_SHEET_FILL
			]}
		></div>
	{/if}

	<div
		class={[
			// down to the screen's bottom on the page's own background, so messages scrolling under
			// the form never show below it; the padding is the form's gap from the bottom
			'w-full bg-background md:pb-2',
			'md:group-data-[chat-form-lifted]/chat-form-host:absolute md:group-data-[chat-form-lifted]/chat-form-host:top-full md:group-data-[chat-form-lifted]/chat-form-host:bg-transparent md:group-data-[chat-form-lifted]/chat-form-host:pb-0'
		]}
	>
		<div
			style:height="{CHAT_FORM_ROW_HEIGHT_PX}px"
			style:min-height="{CHAT_FORM_ROW_HEIGHT_PX}px"
			class="flex w-full flex-wrap items-center gap-x-1 gap-y-1 px-1 pt-1.5"
		></div>
	</div>
</form>

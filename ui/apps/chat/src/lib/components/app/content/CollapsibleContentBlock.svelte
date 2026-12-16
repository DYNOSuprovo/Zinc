<script lang="ts">
	import * as Collapsible from '#lib/llama-ui/components/ui/collapsible/index.ts';
	import { cn } from '#lib/llama-ui/components/ui/utils.ts';
	import ChevronDown from '@lucide/svelte/icons/chevron-down';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import type { Snippet } from 'svelte';
	import type { Component } from 'svelte';

	interface Props {
		open?: boolean;
		class?: string;
		icon?: Component;
		iconClass?: string;
		iconUrl?: string | null;
		title?: string;
		titleSnippet?: Snippet;
		subtitle?: string;
		shimmerTitle?: boolean;
		variant?: 'default' | 'divider';
		collapsible?: boolean;
		flushBody?: boolean;
		/** Thinking/tool blocks only: the gentler ~150 ms height + opacity open/close. */
		gentle?: boolean;
		/** Shown at the end of the header row, before the chevron. */
		trailing?: Snippet;
		/** Shown right after the title, e.g. a live timer. */
		titleSuffix?: Snippet;
		pinnedChevron?: boolean;
		onToggle?: () => void;
		children: Snippet;
	}

	let {
		children,
		class: className = '',
		collapsible = true,
		flushBody = false,
		gentle = false,
		icon: IconComponent,
		iconClass = ICON_CLASS_DEFAULT,
		iconUrl = null,
		onToggle,
		open = $bindable(false),
		pinnedChevron = false,
		shimmerTitle = false,
		subtitle,
		title = '',
		titleSnippet,
		titleSuffix,
		trailing,
		variant = 'default'
	}: Props = $props();

	function hideBrokenIcon(event: Event) {
		(event.currentTarget as HTMLImageElement).style.display = 'none';
	}
</script>

{#snippet toggleIcon(layoutClass: string)}
	{#if iconUrl}
		<img
			alt=""
			class={cn('shrink-0 rounded-sm', layoutClass, iconClass)}
			onerror={hideBrokenIcon}
			src={iconUrl}
		/>
	{:else if IconComponent}
		<IconComponent class={cn('shrink-0 text-muted-foreground/60', layoutClass, iconClass)} />
	{/if}
{/snippet}

{#snippet dividerRow()}
	<span aria-hidden="true" class="h-px min-w-4 flex-1 bg-current opacity-25"></span>

	<div class="flex min-w-0 items-center gap-1.5">
		{@render toggleIcon('')}

		{@render toggleTitle('text-caption whitespace-nowrap')}

		{#if collapsible}
			<ChevronDown
				class={cn(
					'size-3.5 shrink-0 text-muted-foreground/60 transition-transform duration-150 ease-out',
					open && 'rotate-180'
				)}
			/>
		{/if}
	</div>

	<span aria-hidden="true" class="h-px min-w-4 flex-1 bg-current opacity-25"></span>
{/snippet}

<!-- Pinned, it is always visible and points right until open; otherwise it
     appears on hover and flips. -->
{#snippet chevron()}
	<ChevronDown
		class={cn(
			'shrink-0 text-muted-foreground/60 duration-150 ease-out',
			pinnedChevron
				? ['mt-1 size-3.5 transition-transform', !open && '-rotate-90']
				: [
						'mt-0.75 size-4 opacity-0 transition-all group-hover/collapsible:opacity-100',
						open && 'rotate-180'
					]
		)}
	/>
{/snippet}

{#snippet toggleTitle(layoutClass: string)}
	<span
		class={cn(
			'min-w-0 font-medium',
			layoutClass,
			shimmerTitle ? 'shimmer-text' : 'text-foreground/80'
		)}
	>
		{#if titleSnippet}
			{@render titleSnippet()}
		{:else}
			{title}
		{/if}
	</span>

	{#if subtitle}
		<span class="text-caption italic text-muted-foreground/70">{subtitle}</span>
	{/if}

	{#if shimmerTitle}
		<!-- the shimmer is the only sign that this is still running -->
		<span class="sr-only">in progress</span>
	{/if}

	{#if titleSuffix}
		<span class="shrink-0 text-body-sm empty:hidden">{@render titleSuffix()}</span>
	{/if}
{/snippet}

<Collapsible.Root
	class={cn('group/collapsible', 'my-0!', className)}
	onOpenChange={(value) => {
		open = value;
		onToggle?.();
	}}
	{open}
>
	{#if variant === 'divider' && !collapsible}
		<div class="flex w-full items-center gap-2 py-1.5 text-muted-foreground">
			{@render dividerRow()}
		</div>
	{:else if variant === 'divider'}
		<Collapsible.Trigger
			class="flex w-full cursor-pointer items-center gap-2 py-1.5 text-muted-foreground"
		>
			{@render dividerRow()}

			<span class="sr-only">Toggle content</span>
		</Collapsible.Trigger>
	{:else}
		<Collapsible.Trigger
			class={cn(
				'flex w-full cursor-pointer items-start justify-between gap-2 text-left',
				'py-1.5 pr-1'
			)}
		>
			<div
				class={cn(
					'flex min-w-0 items-start gap-2 text-muted-foreground',
					pinnedChevron && 'flex-1'
				)}
			>
				{@render toggleIcon('mt-0.75')}

				{@render toggleTitle('overflow-x-auto text-body-sm')}
			</div>

			{#if trailing}
				<div class="ml-auto flex shrink-0 items-center">
					{@render trailing()}
				</div>
			{/if}

			{@render chevron()}

			<span class="sr-only">Toggle content</span>
		</Collapsible.Trigger>
	{/if}

	{#if collapsible}
		<!-- The body unmounts once the collapse is over, so a closed block costs
		     nothing while tokens stream past it. -->
		<Collapsible.Content {gentle}>
			<div class="pl-1.5 grid min-w-0" style="min-height: var(--min-message-height);">
				<div
					class={cn('min-w-0 pb-2 my-2', !flushBody && 'border-l border-muted-foreground/20 pl-4')}
					data-slot="collapsible-body"
				>
					{@render children()}
				</div>
			</div>
		</Collapsible.Content>
	{/if}
</Collapsible.Root>

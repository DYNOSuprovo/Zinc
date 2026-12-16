<script lang="ts">
	import { Check, LoaderCircle, ShieldQuestion, X } from '@lucide/svelte';
	import { ChatMessageActionCardPermissionRequest, CollapsibleContentBlock } from '#lib/components/app/index.ts';
	import { chatStore } from '#lib/stores/index.ts';
	import type { ToolStep } from '#lib/types/index.ts';

	let { steps }: { steps: ToolStep[] } = $props();
	let open = $state<Record<string, boolean>>({});

	const NAMES: Record<string, string> = {
		fetch_url: 'Read a page',
		read_file: 'Read a file',
		run_code: 'Run code',
		search_files: 'Search the files',
		web_search: 'Search the web'
	};
	const title = (t: ToolStep) =>
		t.summary || NAMES[t.name] || t.name.replace(/^mcp__([^_]+)__/, '$1: ').replace(/_/g, ' ');
	const show = (a: unknown) => (typeof a === 'string' ? a : JSON.stringify(a, null, 2));
	const secs = (ms: number) => `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)} s`;
</script>

<div class="flex flex-col">
	{#each steps as t (t.id)}
		{@const done = t.ok !== undefined}
		<CollapsibleContentBlock
			gentle
			icon={t.waiting ? ShieldQuestion : !done ? LoaderCircle : t.ok ? Check : X}
			iconClass="size-icon-sm {!done && !t.waiting ? 'animate-spin' : ''} {done && !t.ok ? 'text-destructive' : ''}"
			onToggle={() => (open[t.id] = !open[t.id])}
			open={!!open[t.id]}
			pinnedChevron
			shimmerTitle={!done && !t.waiting}
			subtitle={t.ms !== undefined ? secs(t.ms) : undefined}
			title={title(t)}
		>
			<div class="space-y-2 text-caption">
				{#if t.args !== undefined}
					<pre class="max-h-48 overflow-auto rounded-md bg-(--surface-code) px-3 py-2 whitespace-pre-wrap break-words">{show(t.args)}</pre>
				{/if}
				{#if t.preview}
					<pre class="max-h-64 overflow-auto rounded-md bg-(--surface-code) px-3 py-2 whitespace-pre-wrap break-words">{t.preview}</pre>
				{/if}
				{#each t.files ?? [] as f (f.url)}
					<a class="block underline" href={`.${f.url}`} rel="noopener" target="_blank">{f.name}</a>
					{#if /\.(png|jpe?g|gif|webp|svg)$/i.test(f.name)}
						<img alt={f.name} class="max-h-80 rounded-md" src={`.${f.url}`} />
					{/if}
				{/each}
			</div>
		</CollapsibleContentBlock>

		{#if t.waiting}
			<ChatMessageActionCardPermissionRequest
				args={t.args === undefined ? undefined : show(t.args)}
				onDecision={(d) => chatStore.approve(t, d)}
				toolName={t.name}
				untrusted={t.reason === 'untrusted_content'}
			/>
		{/if}
	{/each}
</div>

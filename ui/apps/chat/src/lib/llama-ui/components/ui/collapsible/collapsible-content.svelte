<script lang="ts">
	import CollapsibleRegion from './collapsible-region.svelte';
	import { Collapsible as CollapsiblePrimitive } from 'bits-ui';

	type Props = Omit<CollapsiblePrimitive.ContentProps, 'child' | 'forceMount' | 'hiddenUntilFound'> & {
		/** Thinking/tool blocks only: the gentler ~150 ms height + opacity open/close. */
		gentle?: boolean;
	};

	let { children, gentle = false, ref = $bindable(null), ...restProps }: Props = $props();
</script>

<CollapsiblePrimitive.Content bind:ref data-slot="collapsible-content" forceMount {...restProps}>
	{#snippet child({ open, props })}
		<CollapsibleRegion {...props} {gentle} {open}>
			{@render children?.()}
		</CollapsibleRegion>
	{/snippet}
</CollapsiblePrimitive.Content>

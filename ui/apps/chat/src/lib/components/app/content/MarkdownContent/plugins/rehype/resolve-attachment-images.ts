import { AttachmentType } from '#lib/enums/index.ts';
import type { DatabaseMessageExtra, DatabaseMessageExtraImageFile } from '#lib/types/database.js';
import { safeHref } from '#lib/utils/safe-url.ts';
import type { Element, Root as HastRoot } from 'hast';
import { visit } from 'unist-util-visit';

// An <img> loads as soon as it renders, so model output must not name an external
// host (a fetched page can steer the model to leak chat text in the URL). Only a
// matched attachment, data:image/*, blob:, or a same-origin path stays an image;
// anything else becomes a link the reader has to click.
function isAllowedImageSrc(src: string): boolean {
	// browsers drop leading spaces/controls and tabs/newlines before the scheme
	// eslint-disable-next-line no-control-regex
	const clean = src.replace(/[\u0000- ]/g, '');
	if (!clean) return false;
	if (/^data:image\//i.test(clean) || /^blob:/i.test(clean)) return true;
	if (/^[a-z][a-z0-9+.-]*:/i.test(clean)) return false;
	return !/^[/\\]{2}/.test(clean); // one leading /, or relative; never //
}

function hostOf(src: string): string | null {
	try {
		return new URL(src.startsWith('//') ? `https:${src}` : src).host || null;
	} catch {
		return null;
	}
}

export function rehypeResolveAttachmentImages(options: { attachments?: DatabaseMessageExtra[] }) {
	return (tree: HastRoot) => {
		visit(tree, 'element', (node, index, parent) => {
			if (node.tagName !== 'img' || !node.properties?.src) return;
			const src = String(node.properties.src);
			const attachment = options.attachments?.find(
				(a): a is DatabaseMessageExtraImageFile =>
					a.type === AttachmentType.IMAGE && a.name === src
			);
			if (attachment?.base64Url) node.properties.src = attachment.base64Url;
			else if (!isAllowedImageSrc(src)) {
				if (!parent || index === undefined) return;
				const href = safeHref(src);
				const alt = typeof node.properties.alt === 'string' ? node.properties.alt.trim() : '';
				const link: Element = {
					type: 'element',
					tagName: 'a',
					properties: {
						...(href ? { href } : {}),
						target: '_blank',
						rel: ['noopener', 'noreferrer']
					},
					children: [{ type: 'text', value: alt || hostOf(src) || src }]
				};
				parent.children[index] = link;
				return;
			}
			node.properties.referrerPolicy = 'no-referrer';
		});
	};
}

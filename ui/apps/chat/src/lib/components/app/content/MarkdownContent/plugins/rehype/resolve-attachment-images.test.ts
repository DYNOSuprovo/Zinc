// bun test
import { expect, test } from 'bun:test';
import { AttachmentType } from '#lib/enums/index.ts';
import type { DatabaseMessageExtra } from '#lib/types/database.js';
import type { Element, Root } from 'hast';
import rehypeStringify from 'rehype-stringify';
import remarkRehype from 'remark-rehype';
import { remark } from 'remark';
import { unified } from 'unified';
import { rehypeResolveAttachmentImages } from './resolve-attachment-images';

const atts: DatabaseMessageExtra[] = [
	{ type: AttachmentType.IMAGE, name: 'cat.png', base64Url: 'data:image/png;base64,ATT' }
];

async function render(md: string, attachments?: DatabaseMessageExtra[]): Promise<{ tree: Root; html: string }> {
	const tree = (await remark().use(remarkRehype).run(remark().parse(md))) as Root;
	(rehypeResolveAttachmentImages as unknown as (o: { attachments?: DatabaseMessageExtra[] }) => (t: Root) => void)({ attachments })(tree);
	const html = unified().use(rehypeStringify).stringify(tree);
	return { tree, html };
}

function collect(tree: Root, tag: string): Element[] {
	const out: Element[] = [];
	const walk = (n: { children?: unknown[] }) => {
		for (const c of (n.children ?? []) as { tagName?: string; children?: unknown[] }[]) {
			if (c.tagName === tag) out.push(c as Element);
			walk(c);
		}
	};
	walk(tree);
	return out;
}
const text = (n: Element): string => (n.children ?? []).map((c) => ('value' in c ? String(c.value) : text(c as Element))).join('');

for (const src of ['https://x/p', '//x/p', 'HTTP://x/p']) {
	test(`external ${src} becomes a link, not an img`, async () => {
		const { tree, html } = await render(`![a cat](${src})`);
		expect(collect(tree, 'img')).toHaveLength(0);
		expect(html).not.toContain('<img');
		const [a] = collect(tree, 'a');
		expect(a).toBeDefined();
		expect(a.properties.href).toBe(src);
		expect(a.properties.target).toBe('_blank');
		expect(a.properties.rel).toEqual(['noopener', 'noreferrer']);
		expect(text(a)).toBe('a cat');
	});
}

test('no alt: the link text is the host', async () => {
	const { tree } = await render('![](https://example.com/secret?d=hi)');
	const [a] = collect(tree, 'a');
	expect(text(a)).toBe('example.com');
	expect(a.properties.href).toBe('https://example.com/secret?d=hi');
});

test('data:text/html is not an image and gets no href', async () => {
	const { tree } = await render('![x](data:text/html;base64,PHNjcmlwdD4=)');
	expect(collect(tree, 'img')).toHaveLength(0);
	const [a] = collect(tree, 'a');
	expect(a.properties.href).toBeUndefined();
	expect(text(a)).toBe('x');
});

test('an attachment name resolves to its base64Url', async () => {
	const { tree } = await render('![cat](cat.png)', atts);
	const [img] = collect(tree, 'img');
	expect(img.properties.src).toBe('data:image/png;base64,ATT');
	expect(img.properties.referrerPolicy).toBe('no-referrer');
});

for (const src of ['data:image/png;base64,AAAA', '/zinc/files/abc', './zinc/files/abc', 'images/p.png']) {
	test(`${src} stays an image, with no-referrer`, async () => {
		const { tree } = await render(`![x](${src})`);
		const [img] = collect(tree, 'img');
		expect(img).toBeDefined();
		expect(img.properties.src).toBe(src);
		expect(img.properties.referrerPolicy).toBe('no-referrer');
		expect(collect(tree, 'a')).toHaveLength(0);
	});
}

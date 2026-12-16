// ZInC: a turn is one POST to zn, which stores it and runs the tools (docs/29). Without the
// conversations API it falls back to /v1/chat/completions with the messages in memory.
import type { ChatMessageTimings, ChatUploadedFile, DatabaseMessage, DatabaseMessageExtra, ToolStep } from '#lib/types/index.ts';
import { AttachmentType, MessageRole } from '#lib/enums/index.ts';
import { call, json, stream } from '#lib/services/zn.service.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { replyDone, replyStarted } from '#lib/components/app/zinc/zinc-notify.ts';
import { goto } from '#lib/utils/navigation.ts';
import { RouterService } from '#lib/services/router.service.ts';
import { ReadAhead } from '#lib/components/app/zinc/read-ahead/read-ahead.ts';

type Delta = { choices?: { delta?: { content?: string; reasoning_content?: string } }[]; timings?: ChatMessageTimings; error?: { message?: string } };
type ZincEvent =
	| ({ type: 'tool_start' | 'tool_approval' | 'tool_end' } & ToolStep)
	| { type: 'tool_progress'; summary: string }
	| { type: 'title'; title: string }
	| { type: 'start' }
	| { type: 'stored'; id?: string; stats?: ChatMessageTimings };

const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

class ChatStore {
	/** the conversation whose reply is streaming, if any */
	private loadingConv = $state<string | null>(null);
	private abort: AbortController | null = null;
	errorDialogState = $state<{ type: 'server' | 'timeout'; message: string } | null>(null);

	get isLoading(): boolean {
		return this.loadingConv !== null && this.loadingConv === (conversationsStore.activeConversation?.id ?? null);
	}
	isStreaming(): boolean {
		return this.isLoading;
	}
	get isReasoning(): boolean {
		const last = conversationsStore.activeMessages.at(-1);
		return this.isLoading && !!last?.reasoningContent && !last.content;
	}
	getAllLoadingChats(): string[] {
		return this.loadingConv ? [this.loadingConv] : [];
	}
	dismissErrorDialog() {
		this.errorDialogState = null;
	}

	/** zn reads the message box ahead (src/server/draft.zig); a chat with no conversation yet drafts as "new" */
	private ahead = new ReadAhead((d, signal) =>
		call(`/zinc/conversations/${encodeURIComponent(d.conversation)}/draft`, {
			body: JSON.stringify({ content: d.content, attachments: d.attachments, settings: this.turnSettings() }),
			headers: { 'Content-Type': 'application/json' },
			method: 'POST',
			signal
		})
	);

	/** the box changed (`pasted`: a paste); nothing happens while a reply streams or with read ahead off */
	readAhead(text: string, pasted = false, attachments: string[] = []): void {
		if (conversationsStore.mode !== 'full' || settingsStore.config.zincReadAhead === false || this.loadingConv) return this.ahead.clear();
		const id = conversationsStore.activeConversation?.id ?? 'new';
		if (pasted) this.ahead.pasted(id, text, attachments);
		else this.ahead.typed(id, text, attachments);
	}

	/** an attachment was added: upload it, then pre-read it (encode + prefill) at once */
	async attachReadAhead(files: ChatUploadedFile[], text: string): Promise<void> {
		if (conversationsStore.mode !== 'full' || settingsStore.config.zincReadAhead === false || this.loadingConv) return;
		const id = conversationsStore.activeConversation?.id ?? 'new';
		const ids: string[] = [];
		for (const f of files) {
			try {
				ids.push((await upload(f)).id);
			} catch {
				return;
			}
		}
		this.ahead.attached(id, text, ids);
	}

	clearReadAhead(): void {
		this.ahead.clear();
	}

	/** the settings a turn runs with: thinking level and tools, from the composer */
	private turnSettings() {
		const c = settingsStore.config;
		// the tools' mode is in zn's settings already; a turn takes on/off and the sampling basics
		const sampling = Object.fromEntries(
			['temperature', 'top_p', 'top_k', 'max_tokens', 'presence_penalty', 'frequency_penalty', 'repetition_penalty'].flatMap((k) => (String(c[k] ?? '').trim() !== '' && Number.isFinite(Number(c[k])) ? [[k, Number(c[k])]] : []))
		);
		// ZInC: rich answers only when on, so a turn without them is sent as before
		return { thinking: c.zincThinking ?? 'auto', tools: c.zincTools !== false, ...sampling, ...(c.zincRich === true ? { rich: true } : {}) };
	}

	async sendMessage(content: string, files: ChatUploadedFile[] = []): Promise<void> {
		const full = conversationsStore.mode === 'full';
		this.ahead.clear(); // the send is the real request: the draft in flight ends
		let conv = conversationsStore.activeConversation;
		const attachments = full ? await Promise.all(files.map(upload)) : [];
		if (!conv) {
			conv = await conversationsStore.createConversation();
			await goto(RouterService.chat(conv.id));
		}
		const msgs = conversationsStore.activeMessages;
		const user: DatabaseMessage = {
			children: [],
			content,
			convId: conv.id,
			extra: files.map(toExtra),
			id: uid(),
			parent: msgs.at(-1)?.id ?? null,
			role: MessageRole.USER,
			timestamp: Date.now(),
			type: 'text'
		};
		conversationsStore.addMessageToActive(user);
		await this.run(
			conv.id,
			full ? `/zinc/conversations/${encodeURIComponent(conv.id)}/messages` : '/v1/chat/completions',
			full ? { attachments: attachments.map((a) => a.id), content, settings: this.turnSettings() } : this.legacyBody()
		);
	}

	async regenerateMessageWithBranching(messageId?: string): Promise<void> {
		const conv = conversationsStore.activeConversation;
		if (!conv || this.loadingConv) return;
		const msgs = conversationsStore.activeMessages;
		const i = messageId ? msgs.findIndex((m) => m.id === messageId) : msgs.length - 1;
		if (i >= 0 && msgs[i].role === MessageRole.ASSISTANT) msgs.splice(i);
		const full = conversationsStore.mode === 'full';
		await this.run(
			conv.id,
			full ? `/zinc/conversations/${encodeURIComponent(conv.id)}/regenerate` : '/v1/chat/completions',
			full ? { settings: this.turnSettings() } : this.legacyBody()
		);
	}

	stopGeneration(): void {
		const id = this.loadingConv;
		this.abort?.abort();
		this.abort = null;
		if (id && conversationsStore.mode === 'full')
			void call(`/zinc/conversations/${encodeURIComponent(id)}/stop`, { method: 'POST' }).catch(() => {});
	}
	stopGenerationForChat(id: string): void {
		if (id === this.loadingConv) this.stopGeneration();
	}

	/** "Answer now": the reply keeps streaming; zn ends the thinking/tools and answers with what it has */
	answerNow(): void {
		const id = this.loadingConv;
		if (id && conversationsStore.mode === 'full')
			void call(`/zinc/conversations/${encodeURIComponent(id)}/answer-now`, { method: 'POST' }).catch(() => {});
	}

	/** manual mode: Allow / Deny / Always for a waiting tool call */
	async approve(step: ToolStep, decision: 'allow' | 'deny' | 'always'): Promise<void> {
		step.waiting = false;
		const conversation = conversationsStore.activeConversation?.id;
		await json('/zinc/tools/approve', 'POST', { conversation, decision, id: step.id }).catch((e) =>
			this.fail(e)
		);
	}

	/** reattach to a reply still running in zn (after a reload or switching chats) */
	async reattach(convId: string): Promise<void> {
		if (conversationsStore.mode !== 'full' || this.loadingConv) return;
		await this.run(convId, `/zinc/conversations/${encodeURIComponent(convId)}/stream`, undefined, true);
	}

	private legacyBody() {
		const c = settingsStore.config;
		const sys = (c.systemMessage as string | undefined)?.trim();
		const messages: unknown[] = sys ? [{ content: sys, role: 'system' }] : [];
		for (const m of conversationsStore.activeMessages) messages.push({ content: legacyContent(m), role: m.role });
		const t = this.turnSettings().thinking;
		const think = t === 'off' ? { chat_template_kwargs: { enable_thinking: false } } : { reasoning_effort: t };
		return { messages, stream: true, timings_per_token: true, ...think };
	}

	private fail(e: unknown) {
		if (e instanceof DOMException && e.name === 'AbortError') return;
		this.errorDialogState = { message: e instanceof Error ? e.message : String(e), type: 'server' };
	}

	private async run(convId: string, path: string, body: unknown, quietIfNone = false) {
		const msgs = conversationsStore.activeMessages;
		msgs.push({
			children: [],
			content: '',
			convId,
			id: uid(),
			parent: msgs.at(-1)?.id ?? null,
			reasoningContent: '',
			role: MessageRole.ASSISTANT,
			timestamp: Date.now(),
			tools: [],
			type: 'text'
		});
		const m = msgs.at(-1)!;
		const ctl = (this.abort = new AbortController());
		this.loadingConv = convId;
		const started = replyStarted();
		let text = '';
		let think = '';
		let frame = 0;
		const flush = () => {
			frame = 0;
			m.content += text;
			m.reasoningContent = (m.reasoningContent ?? '') + think;
			text = think = '';
		};
		try {
			await stream(
				path,
				body,
				(event, data) => {
					// zn still runs the reply: its stored partial gives way to the replay
					const partial = quietIfNone && conversationsStore.partialId;
					if (partial) {
						conversationsStore.partialId = null;
						const i = msgs.findIndex((x) => x.id === partial);
						if (i >= 0) msgs.splice(i, 1);
					}
					if (event === 'zinc') return this.onZinc(convId, m, data as ZincEvent);
					const d = data as Delta;
					if (d.error) throw new Error(d.error.message ?? 'server error');
					const delta = d.choices?.[0]?.delta;
					if (delta?.content) text += delta.content;
					if (delta?.reasoning_content) think += delta.reasoning_content;
					if (d.timings) m.timings = d.timings;
					frame ||= requestAnimationFrame(flush);
				},
				ctl.signal
			);
		} catch (e) {
			if (!quietIfNone) this.fail(e);
		} finally {
			if (frame) cancelAnimationFrame(frame);
			flush();
			if (quietIfNone && !m.content && !m.reasoningContent && !m.tools?.length) msgs.splice(msgs.indexOf(m), 1);
			if (this.abort === ctl) this.abort = null;
			this.loadingConv = null;
			if (!ctl.signal.aborted) replyDone(started, m.timings?.predicted_n);
			conversationsStore.touch(convId);
		}
	}

	private onZinc(convId: string, m: DatabaseMessage, ev: ZincEvent) {
		if (ev.type === 'title') return conversationsStore.applyTitle(convId, ev.title);
		if (ev.type === 'stored') {
			if (ev.stats) m.timings = ev.stats;
			return;
		}
		if (ev.type === 'start' || !String(ev.type).startsWith('tool_')) return; // start and newer kinds
		if (ev.type === 'tool_progress') {
			// live "fetching example.com…": update the latest running step, don't add one
			const running = [...(m.tools ?? [])].reverse().find((t) => t.waiting !== true && !t.ok && !t.preview);
			if (running) running.summary = ev.summary;
			return;
		}
		const { type, ...fields } = ev;
		const tools = (m.tools ??= []);
		let step = tools.find((t) => t.id === fields.id);
		if (!step) {
			tools.push({ ...fields });
			step = tools.at(-1)!;
		} else Object.assign(step, fields);
		step.waiting = type === 'tool_approval';
	}
}

async function upload(f: ChatUploadedFile): Promise<{ id: string }> {
	const name = (f.file as File & { webkitRelativePath?: string }).webkitRelativePath || f.name;
	const r = await call('/zinc/files', { body: f.file, headers: { 'X-Filename': encodeURIComponent(name) }, method: 'POST' });
	return r.json();
}

function toExtra(f: ChatUploadedFile): DatabaseMessageExtra {
	return f.type.startsWith('image/') && f.preview
		? { base64Url: f.preview, name: f.name, type: AttachmentType.IMAGE }
		: { content: f.textContent ?? '', name: f.name, type: AttachmentType.TEXT };
}

/** the /v1 fallback: images as data URLs, text files inline */
function legacyContent(m: DatabaseMessage) {
	if (!m.extra?.length) return m.content;
	const parts: unknown[] = [];
	for (const x of m.extra) {
		if (x.type === AttachmentType.IMAGE) parts.push({ image_url: { url: x.base64Url }, type: 'image_url' });
		else if ('content' in x && x.content) parts.push({ text: `${x.name}:\n\`\`\`\n${x.content}\n\`\`\``, type: 'text' });
	}
	parts.push({ text: m.content, type: 'text' });
	return parts;
}

export const chatStore = new ChatStore();

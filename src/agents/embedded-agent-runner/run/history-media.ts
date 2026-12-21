import path from "node:path";
import { asNonArrayRecord } from "@openclaw/normalization-core/record-coerce";
import type { ImageContent, UserMessage } from "../../../llm/types.js";
import { buildInboundMediaUriFromPath } from "../../../media/inbound-media-path.js";
import type { MediaFact } from "../../../media/media-facts.js";
import type { AgentMessage } from "../../runtime/index.js";
import type { ProviderPromptState } from "../provider-prompt-state.js";
import { resolveMediaFactLocalRef } from "./images.media-refs.js";
import { readPersistedImageBlockFactIndexes } from "./prompt-image-metadata.js";

const MAX_HISTORY_IMAGES = 8;
const MAX_HISTORY_IMAGE_BYTES = 8 * 1024 * 1024;
const MAX_HISTORY_FILE_BYTES = 64 * 1024;
const FILE_BLOCK = /<file name="([^"<>\r\n]+)"(?: mime="[^"<>]+")?>(?:(?!<file\b).)*?<\/file>/gs;

export const projectedHistoryImages = Symbol("projectedHistoryImages");

export function isPromptUserTurn(message: AgentMessage | undefined): message is UserMessage {
  return (
    message?.role === "user" &&
    !message.runtimeContextCarrier &&
    !message.runtimeContext &&
    !message.operatorMessage
  );
}

function createHistoryBudget(maxBytes: number, maxCount = Infinity) {
  const sizes: number[] = [];
  let bytes = 0;
  return {
    omitted: 0,
    get included() {
      return sizes.length > this.omitted;
    },
    add(size: number) {
      sizes.push(size);
      bytes += size;
      if (bytes <= maxBytes && sizes.length - this.omitted <= maxCount) {
        return;
      }
      const targetBytes = Math.min(maxBytes, Math.max(maxBytes / 2, size));
      while (bytes > targetBytes || sizes.length - this.omitted > maxCount / 2) {
        bytes -= sizes[this.omitted++]!;
      }
    },
  };
}

export function projectHistoryMedia({
  messages,
  original,
  activeUserIndex,
  imageFacts,
  promptState,
  onHistoryMediaPruned,
}: {
  messages: AgentMessage[];
  original: AgentMessage[];
  activeUserIndex: number;
  imageFacts: ReadonlyMap<ImageContent, MediaFact>;
  promptState?: ProviderPromptState;
  onHistoryMediaPruned?: () => void;
}): AgentMessage[] {
  const omit = promptState?.historyMedia === "omit";
  const images = createHistoryBudget(MAX_HISTORY_IMAGE_BYTES, MAX_HISTORY_IMAGES);
  const files = createHistoryBudget(MAX_HISTORY_FILE_BYTES);

  function historyUserAt(index: number) {
    const message = messages[index];
    return message?.role === "user" && isPromptUserTurn(original[index]) ? message : undefined;
  }

  function countFiles(text: string) {
    if (text.includes("<file ")) {
      for (const match of text.matchAll(FILE_BLOCK)) {
        files.add(Buffer.byteLength(match[0]));
      }
    }
  }

  if (!omit) {
    let previousOmissions = 0;
    for (let index = 0; index < activeUserIndex; index++) {
      const message = historyUserAt(index);
      if (!message) {
        continue;
      }
      previousOmissions = images.omitted + files.omitted;
      if (typeof message.content === "string") {
        countFiles(message.content);
        continue;
      }
      for (const block of message.content) {
        if (block.type === "image") {
          images.add(block.data.length);
        } else if (block.type === "text") {
          countFiles(block.text);
        }
      }
    }
    if (promptState) {
      promptState.historyMedia = images.included || files.included ? "included" : undefined;
    }
    if (
      images.omitted + files.omitted > previousOmissions &&
      original.findLastIndex((message) => message.role === "assistant") < activeUserIndex
    ) {
      onHistoryMediaPruned?.();
    }
  }
  let remainingImages = omit ? Infinity : images.omitted;
  let remainingFiles = omit ? Infinity : files.omitted;

  function projectFiles(text: string): string {
    if (remainingFiles <= 0 || !text.includes("<file ")) {
      return text;
    }
    return text.replace(FILE_BLOCK, (block: string, name: string) =>
      remainingFiles-- > 0 ? `(file omitted: ${name})` : block,
    );
  }

  let projected: AgentMessage[] | undefined;
  for (
    let index = 0;
    index < activeUserIndex && (remainingImages > 0 || remainingFiles > 0);
    index++
  ) {
    const message = historyUserAt(index);
    if (!message) {
      continue;
    }
    const { content } = message;
    if (typeof content === "string") {
      const text = projectFiles(content);
      if (text !== content) {
        (projected ??= messages.slice())[index] = { ...message, content: text };
      }
      continue;
    }
    let next: typeof content | undefined;
    let omittedImages = 0;
    for (let i = 0; i < content.length; i++) {
      const block = content[i];
      if (block?.type === "image" && remainingImages-- > 0) {
        omittedImages++;
        const fact = imageFacts.get(block);
        const ref = fact && resolveMediaFactLocalRef(fact)?.raw;
        const location = ref
          ? (buildInboundMediaUriFromPath(ref) ?? path.basename(ref))
          : "history limit reached";
        (next ??= content.slice())[i] = {
          type: "text",
          text: `(image omitted: ${location})`,
        };
      } else if (block?.type === "text") {
        const text = projectFiles(block.text);
        if (text !== block.text) {
          (next ??= content.slice())[i] = { ...block, text };
        }
      }
    }
    if (next) {
      const indexes = omittedImages && readPersistedImageBlockFactIndexes(message);
      (projected ??= messages.slice())[index] = {
        ...message,
        content: next,
        ...(indexes
          ? {
              [projectedHistoryImages]: true,
              __openclaw: {
                ...asNonArrayRecord(Reflect.get(message, "__openclaw")),
                mediaImageBlockFactIndexes: indexes.slice(omittedImages),
              },
            }
          : {}),
      };
    }
  }
  return projected ?? messages;
}

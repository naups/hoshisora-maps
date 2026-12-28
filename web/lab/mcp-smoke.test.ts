import { afterAll, expect, test } from 'bun:test';
import { Client, StreamableHTTPClientTransport } from '@modelcontextprotocol/client';
import { handleRequest } from './server';

const externalUrl = Bun.env.MCP_TEST_URL;
const server = externalUrl ? undefined : Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: handleRequest });
afterAll(() => server?.stop(true));

test('MCP exposes block analysis tools over Streamable HTTP', async () => {
  const client = new Client({ name: 'block-lab-smoke', version: '1.0.0' });
  const endpoint = externalUrl ? new URL('/mcp', externalUrl) : new URL('/mcp', server!.url);
  await client.connect(new StreamableHTTPClientTransport(endpoint));

  const tools = await client.listTools();
  expect(tools.tools.map((tool) => tool.name).sort()).toEqual([
    'analyze_block',
    'get_block_metadata',
    'get_block_size',
    'get_block_source',
    'get_block_style',
    'list_blocks',
    'render_assembly',
    'render_block',
  ]);

  const result = await client.callTool({
    name: 'analyze_block',
    arguments: { block_id: 'create:windmill_bearing', state: 'facing=south' },
  });
  expect(result.isError).not.toBe(true);
  const text = result.content?.find((item): item is { type: 'text'; text: string } => item.type === 'text')?.text;
  const payload = JSON.parse(text ?? '{}');
  expect(payload.blockId).toBe('create:windmill_bearing');
  expect(payload.model.cuboidCount).toBeGreaterThan(0);
  expect(payload.assets.previewPng).toContain('/api/debug/block/create:windmill_bearing.png');

  const size = await client.callTool({
    name: 'get_block_size',
    arguments: { block_id: 'create:windmill_bearing', state: 'facing=south' },
  });
  const sizeText = size.content?.find((item): item is { type: 'text'; text: string } => item.type === 'text')?.text;
  const sizePayload = JSON.parse(sizeText ?? '{}');
  expect(sizePayload.size).toHaveLength(3);
  expect(sizePayload.cuboidCount).toBeGreaterThan(0);

  await client.close();
});

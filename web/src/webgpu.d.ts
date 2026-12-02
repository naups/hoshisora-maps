interface GPUBuffer {
  destroy(): void;
}
interface GPUTextureView {}
interface GPUTexture {
  createView(): GPUTextureView;
  destroy(): void;
}
interface GPUSampler {}
interface GPUBindGroup {}
interface GPUBindGroupLayout {}
interface GPUShaderModule {}
interface GPURenderPipeline {
  getBindGroupLayout(index: number): GPUBindGroupLayout;
}
interface GPURenderPassEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  setVertexBuffer(slot: number, buffer: GPUBuffer): void;
  setIndexBuffer(buffer: GPUBuffer, format: 'uint16' | 'uint32'): void;
  drawIndexed(indexCount: number): void;
  end(): void;
}
interface GPUCommandEncoder {
  beginRenderPass(desc: unknown): GPURenderPassEncoder;
  finish(): unknown;
}
interface GPUQueue {
  writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: ArrayBufferLike | ArrayBufferView, dataOffset?: number, size?: number): void;
  copyExternalImageToTexture(src: { source: ImageBitmap }, dst: { texture: GPUTexture }, size: [number, number]): void;
  submit(buffers: unknown[]): void;
}
interface GPUDevice {
  queue: GPUQueue;
  createShaderModule(desc: { code: string }): GPUShaderModule;
  createBuffer(desc: { size: number; usage: number }): GPUBuffer;
  createTexture(desc: { size: [number, number, number]; format: string; usage: number }): GPUTexture;
  createSampler(desc: { magFilter: string; minFilter: string }): GPUSampler;
  createRenderPipeline(desc: unknown): GPURenderPipeline;
  createBindGroup(desc: { layout: GPUBindGroupLayout; entries: unknown[] }): GPUBindGroup;
  createCommandEncoder(): GPUCommandEncoder;
  destroy(): void;
}
interface GPUCanvasContext {
  configure(desc: { device: GPUDevice; format: string; alphaMode: string }): void;
  getCurrentTexture(): GPUTexture;
}
interface GPU {
  requestAdapter(): Promise<{ requestDevice(): Promise<GPUDevice> } | null>;
  getPreferredCanvasFormat(): string;
}
declare const GPUBufferUsage: { VERTEX: number; INDEX: number; UNIFORM: number; COPY_DST: number };
declare const GPUTextureUsage: { TEXTURE_BINDING: number; COPY_DST: number; RENDER_ATTACHMENT: number };

package id.hoshisora.maps;

import org.slf4j.Logger;

import java.io.IOException;
import java.net.StandardProtocolFamily;
import java.net.UnixDomainSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;

/**
 * Background daemon thread streaming length-prefixed UTF-8 JSON frames over a Unix domain socket.
 * Never blocks the Minecraft server thread; drops stale snapshots if the daemon is offline.
 */
public final class LiveSocketClient {
    private static final String DEFAULT_SOCKET_PATH = "/run/user/1001/hoshisora-maps.sock";
    private static final long INITIAL_BACKOFF_MS = 1000L;
    private static final long MAX_BACKOFF_MS = 15000L;

    private final Path socketPath;
    private final String helloJson;
    private final Logger logger;
    private final ArrayBlockingQueue<String> queue = new ArrayBlockingQueue<>(2);

    private volatile boolean running = true;
    private Thread worker;
    private SocketChannel channel;

    public LiveSocketClient(String helloJson, Logger logger) {
        this(resolveSocketPath(), helloJson, logger);
    }

    public LiveSocketClient(Path socketPath, String helloJson, Logger logger) {
        this.socketPath = socketPath;
        this.helloJson = helloJson;
        this.logger = logger;
    }

    public static Path resolveSocketPath() {
        String env = System.getenv("HOSHISORA_LIVE_SOCKET");
        if (env != null && !env.isBlank()) {
            return Path.of(env.trim());
        }
        String prop = System.getProperty("hoshisora.live.socket");
        if (prop != null && !prop.isBlank()) {
            return Path.of(prop.trim());
        }
        String xdg = System.getenv("XDG_RUNTIME_DIR");
        if (xdg != null && !xdg.isBlank()) {
            return Path.of(xdg.trim(), "hoshisora-maps.sock");
        }
        return Path.of(DEFAULT_SOCKET_PATH);
    }

    public void start() {
        if (worker != null) {
            return;
        }
        worker = Thread.ofPlatform()
            .name("hoshisora-maps-live")
            .daemon(true)
            .start(this::runLoop);
    }

    public void offerSnapshot(String tickSnapshotJson) {
        if (!running || tickSnapshotJson == null) {
            return;
        }
        if (!queue.offer(tickSnapshotJson)) {
            queue.poll();
            queue.offer(tickSnapshotJson);
        }
    }

    public void stop() {
        running = false;
        closeChannel();
        if (worker != null) {
            worker.interrupt();
        }
    }

    private void runLoop() {
        long backoffMs = INITIAL_BACKOFF_MS;
        long nextConnectAt = 0L;
        boolean loggedOffline = false;

        while (running) {
            String pending;
            try {
                pending = queue.poll(1, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                break;
            }
            if (pending == null || !running) {
                continue;
            }

            if (channel == null || !channel.isOpen()) {
                long now = System.currentTimeMillis();
                if (now < nextConnectAt) {
                    continue;
                }
                if (!tryConnect()) {
                    if (!loggedOffline) {
                        logger.info("[hoshisora-maps] Live socket {} offline; retrying silently in background", socketPath);
                        loggedOffline = true;
                    }
                    nextConnectAt = now + backoffMs;
                    backoffMs = Math.min(backoffMs * 2, MAX_BACKOFF_MS);
                    continue;
                }
                loggedOffline = false;
                backoffMs = INITIAL_BACKOFF_MS;
            }

            if (!writeFrame(pending)) {
                closeChannel();
                nextConnectAt = System.currentTimeMillis() + INITIAL_BACKOFF_MS;
            }
        }
        closeChannel();
    }

    private boolean tryConnect() {
        try {
            SocketChannel ch = SocketChannel.open(StandardProtocolFamily.UNIX);
            ch.connect(UnixDomainSocketAddress.of(socketPath));
            channel = ch;
            if (!writeFrame(helloJson)) {
                closeChannel();
                return false;
            }
            logger.info("[hoshisora-maps] Connected live socket {}", socketPath);
            return true;
        } catch (IOException e) {
            closeChannel();
            return false;
        }
    }

    private boolean writeFrame(String json) {
        SocketChannel ch = channel;
        if (ch == null) {
            return false;
        }
        byte[] payload = json.getBytes(StandardCharsets.UTF_8);
        ByteBuffer buf = ByteBuffer.allocate(4 + payload.length).order(ByteOrder.BIG_ENDIAN);
        buf.putInt(payload.length);
        buf.put(payload);
        buf.flip();
        try {
            while (buf.hasRemaining()) {
                ch.write(buf);
            }
            return true;
        } catch (IOException e) {
            return false;
        }
    }

    private void closeChannel() {
        SocketChannel ch = channel;
        channel = null;
        if (ch != null) {
            try {
                ch.close();
            } catch (IOException ignored) {
            }
        }
    }
}

package com.dotcms.ai.client.langchain4j;

import com.sun.net.httpserver.HttpServer;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import org.junit.After;
import org.junit.Test;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/**
 * Unit tests for {@link AimlApiModelProviderStrategy}.
 *
 * <p>The request-level tests run against local {@link HttpServer} instances, so no network
 * access is needed. They pin down where the API key goes: to the configured base URL only,
 * and never to another host that the base URL redirects to.
 */
public class AimlApiModelProviderStrategyTest {

    private static final String TEST_KEY = "test-key";

    private final List<HttpServer> servers = new CopyOnWriteArrayList<>();

    @After
    public void stopServers() {
        servers.forEach(server -> server.stop(0));
    }

    /**
     * Given no endpoint override,
     * When the base URL is resolved,
     * Then it is exactly https://api.aimlapi.com/v1.
     */
    @Test
    public void test_defaultBaseUrl_isExactAimlApiHost() {
        final URI uri = URI.create(AimlApiModelProviderStrategy.DEFAULT_BASE_URL);
        assertEquals("https", uri.getScheme());
        assertEquals("api.aimlapi.com", uri.getHost());
        assertEquals("/v1", uri.getPath());
        assertEquals(AimlApiModelProviderStrategy.DEFAULT_BASE_URL,
                AimlApiModelProviderStrategy.baseUrl(aimlApiConfig("openai/gpt-4o-mini")));
    }

    /**
     * Given a blank endpoint,
     * When the base URL is resolved,
     * Then the default AI/ML API base URL is used.
     */
    @Test
    public void test_blankEndpoint_fallsBackToDefaultBaseUrl() {
        final ProviderConfig config = ImmutableProviderConfig.builder()
                .from(aimlApiConfig("openai/gpt-4o-mini"))
                .endpoint("  ")
                .build();
        assertEquals(AimlApiModelProviderStrategy.DEFAULT_BASE_URL, AimlApiModelProviderStrategy.baseUrl(config));
    }

    /**
     * Given a valid AI/ML API config,
     * When chat, streaming chat and embedding models are built through the factory,
     * Then each is returned successfully.
     */
    @Test
    public void test_factoryBuildsChatStreamingAndEmbeddingModels() {
        assertNotNull(LangChain4jModelFactory.buildChatModel(aimlApiConfig("openai/gpt-4o-mini")));
        final ProviderConfig streaming = ImmutableProviderConfig.builder()
                .from(aimlApiConfig("openai/gpt-4o-mini"))
                .temperature(0.7)
                .maxTokens(256)
                .maxRetries(1)
                .timeout(30)
                .build();
        assertNotNull(LangChain4jModelFactory.buildStreamingChatModel(streaming));
        final EmbeddingModel embeddings =
                LangChain4jModelFactory.buildEmbeddingModel(aimlApiConfig("openai/text-embedding-3-small"));
        assertNotNull(embeddings);
    }

    /**
     * Given an AI/ML API config,
     * When an image model is requested,
     * Then an UnsupportedOperationException is thrown.
     */
    @Test
    public void test_buildImageModel_throws() {
        assertThrows(UnsupportedOperationException.class,
                () -> LangChain4jModelFactory.buildImageModel(aimlApiConfig("openai/dall-e-3")));
    }

    /**
     * Given an AI/ML API config pointed at a local server,
     * When a chat request is made,
     * Then it goes to {base}/chat/completions with the key as a Bearer token.
     */
    @Test
    public void test_chatRequest_sendsBearerKeyToConfiguredBaseUrl() throws IOException {
        final List<String> seen = new CopyOnWriteArrayList<>();
        final HttpServer server = startServer(seen, exchange -> {
            final byte[] body = ("{\"id\":\"c1\",\"object\":\"chat.completion\",\"created\":1,"
                    + "\"model\":\"openai/gpt-4o-mini\",\"choices\":[{\"index\":0,"
                    + "\"message\":{\"role\":\"assistant\",\"content\":\"pong\"},\"finish_reason\":\"stop\"}],"
                    + "\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}")
                    .getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, body.length);
            exchange.getResponseBody().write(body);
            exchange.close();
        });

        final ChatModel model = LangChain4jModelFactory.buildChatModel(localConfig(server));
        assertEquals("pong", model.chat("ping"));
        assertEquals(List.of("POST /v1/chat/completions Bearer " + TEST_KEY), seen);
    }

    /**
     * Given a base URL that answers with a redirect to a different host,
     * When a chat request is made,
     * Then the API key never reaches the redirect target.
     */
    @Test
    public void test_chatRequest_redirectToOtherHost_doesNotLeakKey() throws IOException {
        final List<String> foreignSeen = new CopyOnWriteArrayList<>();
        final HttpServer foreign = startServer(foreignSeen, exchange -> {
            exchange.sendResponseHeaders(500, -1);
            exchange.close();
        });
        final String foreignUrl = "http://localhost:" + foreign.getAddress().getPort() + "/v1/chat/completions";

        final List<String> originSeen = new CopyOnWriteArrayList<>();
        final HttpServer origin = startServer(originSeen, exchange -> {
            exchange.getResponseHeaders().add("Location", foreignUrl);
            exchange.sendResponseHeaders(307, -1);
            exchange.close();
        });

        final ChatModel model = LangChain4jModelFactory.buildChatModel(localConfig(origin));
        assertThrows(RuntimeException.class, () -> model.chat("ping"));

        assertEquals(List.of("POST /v1/chat/completions Bearer " + TEST_KEY), originSeen);
        assertTrue("API key was forwarded to the redirect target: " + foreignSeen,
                foreignSeen.stream().noneMatch(line -> line.contains(TEST_KEY)));
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private interface Handler {
        void handle(com.sun.net.httpserver.HttpExchange exchange) throws IOException;
    }

    private HttpServer startServer(final List<String> seen, final Handler handler) throws IOException {
        final HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/", exchange -> {
            exchange.getRequestBody().readAllBytes();
            final String auth = exchange.getRequestHeaders().getFirst("Authorization");
            seen.add(exchange.getRequestMethod() + " " + exchange.getRequestURI().getPath() + " " + auth);
            handler.handle(exchange);
        });
        server.start();
        servers.add(server);
        return server;
    }

    private static ProviderConfig localConfig(final HttpServer server) {
        return ImmutableProviderConfig.builder()
                .from(aimlApiConfig("openai/gpt-4o-mini"))
                .endpoint("http://127.0.0.1:" + server.getAddress().getPort() + "/v1")
                .maxRetries(0)
                .timeout(5)
                .build();
    }

    private static ProviderConfig aimlApiConfig(final String model) {
        return ImmutableProviderConfig.builder()
                .provider("aimlapi")
                .model(model)
                .apiKey(TEST_KEY)
                .build();
    }

}

package com.aitestintel.utils;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/**
 * MLPredictionClient.java
 * ------------------------
 * Client to call the Python ML prediction API.
 * Retrieves failure probability scores for test cases.
 *
 * @author Neeraj Yadav
 */
public class MLPredictionClient {

    private static final Logger log = LogManager.getLogger(MLPredictionClient.class);
    private static final String ML_API_URL = System.getProperty(
            "ml.api.url", "http://localhost:8000/predict"
    );

    private final HttpClient httpClient;
    private final ObjectMapper objectMapper;

    public MLPredictionClient() {
        this.httpClient = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build();
        this.objectMapper = new ObjectMapper();
    }

    /**
     * Get failure probability for a specific test ID.
     *
     * @param testId The test identifier
     * @return Failure probability between 0.0 and 1.0
     */
    public double getFailureProbability(String testId) {
        try {
            String requestBody = String.format("{\"test_id\": \"%s\"}", testId);

            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(ML_API_URL))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(requestBody))
                    .timeout(Duration.ofSeconds(10))
                    .build();

            HttpResponse<String> response = httpClient.send(
                    request, HttpResponse.BodyHandlers.ofString()
            );

            if (response.statusCode() == 200) {
                JsonNode json = objectMapper.readTree(response.body());
                return json.get("failure_probability").asDouble();
            }

        } catch (Exception e) {
            log.debug("ML API not available: {} — running without predictions", e.getMessage());
        }

        // Return default low risk if ML service unavailable
        return 0.1;
    }

    /**
     * Convert probability to risk level label.
     *
     * @param probability Failure probability (0.0 - 1.0)
     * @return Risk level string
     */
    public String getRiskLevel(double probability) {
        if (probability < 0.3) return "LOW 🟢";
        if (probability < 0.6) return "MEDIUM 🟡";
        return "HIGH 🔴";
    }
}

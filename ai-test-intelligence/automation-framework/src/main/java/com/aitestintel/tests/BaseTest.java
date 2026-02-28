package com.aitestintel.tests;

import com.aitestintel.utils.MLPredictionClient;
import com.aitestintel.utils.ReportManager;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.openqa.selenium.WebDriver;
import org.openqa.selenium.chrome.ChromeDriver;
import org.openqa.selenium.chrome.ChromeOptions;
import org.testng.ITestContext;
import org.testng.annotations.*;

import java.time.Duration;

/**
 * BaseTest.java
 * --------------
 * Base class for all test classes in the AI Test Intelligence framework.
 * Handles WebDriver setup, ML prediction integration, and reporting.
 *
 * @author Neeraj Yadav
 */
public class BaseTest {

    protected static final Logger log = LogManager.getLogger(BaseTest.class);
    protected WebDriver driver;
    protected MLPredictionClient mlClient;
    protected ReportManager reportManager;

    @BeforeSuite
    public void setUpSuite(ITestContext context) {
        log.info("🚀 Starting AI Test Intelligence Suite");
        reportManager = new ReportManager();
        mlClient = new MLPredictionClient();
        log.info("✅ ML Prediction Client initialized");
    }

    @BeforeMethod
    public void setUp() {
        log.info("🌐 Initializing WebDriver...");
        ChromeOptions options = new ChromeOptions();
        options.addArguments("--headless=new");
        options.addArguments("--no-sandbox");
        options.addArguments("--disable-dev-shm-usage");
        options.addArguments("--window-size=1920,1080");

        driver = new ChromeDriver(options);
        driver.manage().timeouts().implicitlyWait(Duration.ofSeconds(10));
        driver.manage().timeouts().pageLoadTimeout(Duration.ofSeconds(30));
        driver.manage().window().maximize();

        log.info("✅ WebDriver initialized");
    }

    @AfterMethod
    public void tearDown() {
        if (driver != null) {
            driver.quit();
            log.info("🔴 WebDriver closed");
        }
    }

    @AfterSuite
    public void tearDownSuite() {
        if (reportManager != null) {
            reportManager.flush();
        }
        log.info("✅ Test Suite Complete — Check reports/");
    }

    /**
     * Check ML prediction before running a test.
     * Logs a warning if failure risk is HIGH.
     */
    protected void checkMLRisk(String testId, String testName) {
        try {
            double failureProbability = mlClient.getFailureProbability(testId);
            String riskLevel = mlClient.getRiskLevel(failureProbability);

            log.info("🔮 ML Prediction for [{}]: Failure Probability = {:.1f}% | Risk = {}",
                    testName, failureProbability * 100, riskLevel);

            if (failureProbability > 0.6) {
                log.warn("⚠️ HIGH RISK TEST DETECTED: {} — Consider investigating before running!", testName);
            }
        } catch (Exception e) {
            log.warn("ML prediction unavailable for {}: {}", testName, e.getMessage());
        }
    }
}

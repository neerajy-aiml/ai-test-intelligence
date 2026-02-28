package com.aitestintel.tests;

import org.openqa.selenium.By;
import org.openqa.selenium.WebElement;
import org.openqa.selenium.support.ui.ExpectedConditions;
import org.openqa.selenium.support.ui.WebDriverWait;
import org.testng.Assert;
import org.testng.annotations.Test;

import java.time.Duration;

/**
 * LoginTests.java
 * ----------------
 * Sample test class demonstrating AI-enhanced test execution.
 * ML model checks failure probability before each test runs.
 *
 * @author Neeraj Yadav
 */
public class LoginTests extends BaseTest {

    private static final String BASE_URL = System.getProperty("base.url", "https://example-app.com");

    @Test(description = "Verify successful login with valid credentials", priority = 1)
    public void testValidLogin() {
        // 🔮 Check ML risk before executing
        checkMLRisk("T001", "Login_Valid_User");

        log.info("▶️ Executing: testValidLogin");
        driver.get(BASE_URL + "/login");

        WebDriverWait wait = new WebDriverWait(driver, Duration.ofSeconds(15));

        // Enter credentials
        WebElement usernameField = wait.until(
                ExpectedConditions.visibilityOfElementLocated(By.id("username"))
        );
        usernameField.sendKeys("testuser@example.com");

        driver.findElement(By.id("password")).sendKeys("ValidPass@123");
        driver.findElement(By.id("login-btn")).click();

        // Verify dashboard loads
        WebElement dashboard = wait.until(
                ExpectedConditions.visibilityOfElementLocated(By.id("dashboard"))
        );
        Assert.assertTrue(dashboard.isDisplayed(), "Dashboard should be visible after login");
        log.info("✅ testValidLogin PASSED");
    }

    @Test(description = "Verify error message with invalid credentials", priority = 2)
    public void testInvalidLogin() {
        checkMLRisk("T002", "Login_Invalid_Password");

        log.info("▶️ Executing: testInvalidLogin");
        driver.get(BASE_URL + "/login");

        driver.findElement(By.id("username")).sendKeys("invalid@example.com");
        driver.findElement(By.id("password")).sendKeys("WrongPassword");
        driver.findElement(By.id("login-btn")).click();

        WebDriverWait wait = new WebDriverWait(driver, Duration.ofSeconds(10));
        WebElement errorMsg = wait.until(
                ExpectedConditions.visibilityOfElementLocated(By.className("error-message"))
        );

        Assert.assertTrue(errorMsg.isDisplayed(), "Error message should be displayed");
        Assert.assertTrue(
                errorMsg.getText().contains("Invalid credentials"),
                "Error message text should indicate invalid credentials"
        );
        log.info("✅ testInvalidLogin PASSED");
    }

    @Test(description = "Verify login with empty fields shows validation", priority = 3)
    public void testEmptyFieldsLogin() {
        checkMLRisk("T003", "Login_Empty_Fields");

        log.info("▶️ Executing: testEmptyFieldsLogin");
        driver.get(BASE_URL + "/login");

        // Click login without entering credentials
        driver.findElement(By.id("login-btn")).click();

        WebDriverWait wait = new WebDriverWait(driver, Duration.ofSeconds(10));
        WebElement validationError = wait.until(
                ExpectedConditions.visibilityOfElementLocated(By.className("validation-error"))
        );

        Assert.assertTrue(validationError.isDisplayed(), "Validation error should appear for empty fields");
        log.info("✅ testEmptyFieldsLogin PASSED");
    }
}
